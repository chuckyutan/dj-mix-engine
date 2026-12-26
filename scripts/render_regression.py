#!/usr/bin/env python3
"""Golden-master regression harness for the render pipeline.

Purpose: prove that a refactor of the renderers (assemble_beatmatch.py and
friends) is *behaviour preserving* — the rendered audio must not change at all.
Capture a baseline BEFORE touching any renderer, then re-check after every
refactor step.

    # once, before the refactor (and verify the pipeline reproduces itself):
    python scripts/render_regression.py capture --twice

    # after every single refactor step:
    python scripts/render_regression.py check

Why the warp cache must stay WARM (measured, not assumed)
---------------------------------------------------------
rubberband 4.0.0 is NOT deterministic: two identical `--no-cache` renders of the
same arc-spec differ in ~0.03% of samples, clustered into a handful of isolated
one-second spikes reaching -3.9 dBFS. The warp cache freezes each track's
stretched audio on disk, so a warm-cache render IS bit-exact reproducible
(verified: two warm runs of a 24-track spec produced an
identical SHA256).

So: the golden master runs WARM, and the harness reports the assembler's own
"warp cache: N/M tracks reused unchanged" line alongside the audio comparison.
That line is the first thing to read on a failure — if N dropped, the refactor
perturbed a cache key and the audio mismatch is a *false alarm* from a fresh
nondeterministic stretch, not a real behaviour change. Fixing the key (or
re-capturing) is the remedy; do not go hunting in the mixing code.

Fixtures whose stage sets `"cache": "cold"` can therefore only ever be compared
with `--tolerance`; they are excluded from exact-hash checking by design.

What gets recorded
------------------
Per stage: SHA256 of the output file, SHA256 of the decoded PCM (so a pure
container/metadata change is distinguishable from a real audio change), frame
count / rate / channels / subtype, peak, a per-second RMS fingerprint (used to
LOCALISE a mismatch in time — a 2-hour "something differs" is useless), the
--dump-offsets JSON (catches "same audio, shifted segments"), and the warp-cache
hit counts.

Baselines are NOT committed, and are not meant to last. They are valid only for
one warp-cache generation on one machine — `setup` regenerates the fixture audio
byte-identically, but the warp cache it feeds is rebuilt cold, and rubberband is
nondeterministic, so the numbers move. The working order is therefore:

    setup            once per machine (or after projects/_regression is cleaned up)
    <render once>    to warm the warp cache
    capture --twice  immediately before touching a renderer
    <make the change>
    check            after every step

Fixtures that never warp (all-blend ones) do survive a rebuild; the warped ones do
not, and the check says so by reporting the cache-hit drop before the audio diff.

Rendered audio is large and stays
in a scratch dir (default: $TMPDIR, override with --scratch-dir or
$DJMIX_REGRESSION_SCRATCH); it is kept only so a failure can be diffed
sample-accurately against the baseline render.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
REGDIR = ROOT / "scripts" / "regression"
FIXTURES_PATH = REGDIR / "fixtures.json"
BASELINE_DIR = REGDIR / "baselines"
CHOICES_LOG = ROOT / "data" / "mix_choices.jsonl"

BLOCK = 1 << 20            # frames per streaming read
WINDOW_S = 1.0             # RMS fingerprint resolution
CACHE_RE = re.compile(r"warp cache:\s*(\d+)\s*/\s*(\d+)\s+tracks reused")


# ---------------------------------------------------------------- utilities

def _default_scratch() -> Path:
    env = os.environ.get("DJMIX_REGRESSION_SCRATCH")
    if env:
        return Path(env)
    return Path(os.environ.get("TMPDIR", "/tmp")) / "djmix-regression"


def _db(x: float) -> float:
    return 20.0 * math.log10(x) if x > 0 else -float("inf")


def _fmt_db(x: float) -> str:
    return "-inf" if x == -float("inf") else f"{x:.1f}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_audio(path: Path) -> dict:
    """Stream the file once: PCM hash, peak, and a per-second RMS fingerprint."""
    info = sf.info(str(path))
    win = int(round(WINDOW_S * info.samplerate))
    h = hashlib.sha256()
    peak = 0.0
    windows: list[float] = []
    carry = np.zeros((0, info.channels), dtype=np.float32)

    with sf.SoundFile(str(path)) as f:
        while True:
            block = f.read(BLOCK, dtype="float32", always_2d=True)
            if len(block) == 0:
                break
            h.update(np.ascontiguousarray(block).tobytes())
            bp = float(np.abs(block).max())
            if bp > peak:
                peak = bp
            buf = np.concatenate([carry, block]) if len(carry) else block
            n_full = len(buf) // win
            if n_full:
                usable = buf[: n_full * win]
                # RMS across all channels within each window
                r = usable.reshape(n_full, win, info.channels).astype(np.float64)
                windows.extend(np.sqrt((r ** 2).mean(axis=(1, 2))).tolist())
                carry = buf[n_full * win:]
            else:
                carry = buf
    if len(carry):
        windows.append(float(np.sqrt((carry.astype(np.float64) ** 2).mean())))

    return {
        "pcm_sha256": h.hexdigest(),
        "samplerate": info.samplerate,
        "channels": info.channels,
        "frames": info.frames,
        "subtype": info.subtype,
        "duration_s": round(info.frames / info.samplerate, 6),
        "peak": peak,
        "peak_dbfs": round(_db(peak), 4),
        "window_s": WINDOW_S,
        "window_rms": [round(v, 9) for v in windows],
    }


def compare_audio(a: Path, b: Path) -> dict:
    """Sample-accurate diff between two renders of the same length."""
    ia, ib = sf.info(str(a)), sf.info(str(b))
    if (ia.frames, ia.samplerate, ia.channels) != (ib.frames, ib.samplerate, ib.channels):
        return {
            "comparable": False,
            "reason": (f"shape differs: {ia.frames}f/{ia.samplerate}Hz/{ia.channels}ch "
                       f"vs {ib.frames}f/{ib.samplerate}Hz/{ib.channels}ch"),
        }
    max_abs = 0.0
    first_t: float | None = None
    n_diff = 0
    total = 0
    sum_d2 = 0.0
    sum_a2 = 0.0
    worst_t = 0.0
    pos = 0
    with sf.SoundFile(str(a)) as fa, sf.SoundFile(str(b)) as fb:
        while True:
            x = fa.read(BLOCK, dtype="float64", always_2d=True)
            y = fb.read(BLOCK, dtype="float64", always_2d=True)
            if len(x) == 0:
                break
            d = np.abs(x - y)
            m = float(d.max())
            if m > max_abs:
                max_abs = m
                worst_t = (pos + int(np.argmax(d.max(axis=1)))) / ia.samplerate
            nz = d > 0
            c = int(nz.sum())
            if c and first_t is None:
                first_t = (pos + int(np.argmax(nz.any(axis=1)))) / ia.samplerate
            n_diff += c
            total += d.size
            sum_d2 += float((d ** 2).sum())
            sum_a2 += float((x ** 2).sum())
            pos += len(x)
    rms_d = math.sqrt(sum_d2 / total) if total else 0.0
    rms_a = math.sqrt(sum_a2 / total) if total else 0.0
    return {
        "comparable": True,
        "identical": n_diff == 0,
        "differing_samples": n_diff,
        "total_samples": total,
        "differing_pct": round(100.0 * n_diff / total, 6) if total else 0.0,
        "max_abs_delta": max_abs,
        "max_abs_delta_dbfs": round(_db(max_abs), 2),
        "max_delta_at_s": round(worst_t, 3),
        "first_divergence_s": round(first_t, 3) if first_t is not None else None,
        "diff_rms_dbfs": round(_db(rms_d), 2),
        "signal_rms_dbfs": round(_db(rms_a), 2),
        "snr_db": round(_db(rms_a / rms_d), 2) if rms_d > 0 else float("inf"),
    }


def localise_from_fingerprint(base_rms: list[float], new_rms: list[float],
                              window_s: float, limit: int = 12) -> list[dict]:
    """Where did it change? Uses the stored per-second RMS when the baseline
    audio is no longer on disk."""
    n = min(len(base_rms), len(new_rms))
    out = []
    for i in range(n):
        a, b = base_rms[i], new_rms[i]
        if a != b:
            out.append({
                "t_s": round(i * window_s, 3),
                "t_mmss": f"{int(i * window_s) // 60}:{int(i * window_s) % 60:02d}",
                "baseline_rms_dbfs": _fmt_db(_db(a)),
                "new_rms_dbfs": _fmt_db(_db(b)),
                "delta_db": round(_db(b) - _db(a), 3) if a > 0 and b > 0 else None,
            })
            if len(out) >= limit:
                break
    if len(base_rms) != len(new_rms):
        out.append({"note": f"window count differs: {len(base_rms)} -> {len(new_rms)}"})
    return out


# ------------------------------------------------------------------ running

def toolchain_pin() -> dict:
    """Pin the things OUTSIDE the repo that decide what a render sounds like.

    The warp cache makes renders reproducible only for as long as the thing that
    filled it stays the same. rubberband's output differs across versions, and a
    cache entry carries no stamp saying which one produced it — so a `brew
    upgrade rubberband`, or a second machine warming the same shared cache,
    silently changes every later render while the diff looks like a code
    regression. Recording the version turns that into a one-line explanation.
    """
    def first_line(cmd: list[str]) -> str:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            out = (r.stdout + r.stderr).strip().splitlines()
            return out[0][:80] if out else "no output"
        except Exception:
            return "unavailable"
    return {
        "rubberband_cli": first_line(["rubberband", "-V"]),
        "platform": f"{platform.system()}-{platform.machine()}",
        "python": platform.python_version(),
    }


def collect_input_pins(stage: dict) -> dict | None:
    """Fingerprint the inputs the renderer reads but nothing else checks.

    The golden master silently depends on two things outside the code: the source
    files (their resolved path + mtime_ns + size go straight into the warp cache
    key, warp_cache.py:46) and the per-track analysis JSON (it builds the source
    beat grid, which is a live input to the warp but is NOT in the cache key —
    only its downbeat COUNT is caught, via the hashed array's length).

    Pinning both does not change any behaviour. It buys correct attribution: when
    a check fails, it says "your analysis JSON moved" instead of letting you hunt
    through a refactor that was innocent.
    """
    args = stage.get("args", [])
    if "--spec" not in args:
        return None
    spec_path = ROOT / args[args.index("--spec") + 1]
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    proj = ROOT / "projects" / spec["project"]
    used = proj / spec.get("tracks_dir", "tracks/used")
    adir = proj / "analysis"
    sources, analyses = {}, {}
    for ts in spec.get("tracks", []):
        p = used / ts["file"]
        if p.exists():
            st = p.stat()
            # exactly the fields warp_cache_key hashes
            sources[ts["file"]] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size}
        aj = adir / (Path(ts["file"]).stem + ".json")
        if aj.exists():
            analyses[aj.name] = sha256_file(aj)[:16]
    return {"spec_sha256": sha256_file(spec_path)[:16],
            "sources": sources, "analysis": analyses}


def diff_pins(old: dict | None, new: dict | None) -> list[str]:
    """Human-readable list of which pinned inputs moved."""
    if not old or not new:
        return []
    out = []
    if old.get("spec_sha256") != new.get("spec_sha256"):
        out.append("the arc-spec itself changed")
    for kind in ("sources", "analysis"):
        o, nw = old.get(kind, {}), new.get(kind, {})
        for k in sorted(set(o) | set(nw)):
            if k not in o:
                out.append(f"{kind}: {k} is new")
            elif k not in nw:
                out.append(f"{kind}: {k} disappeared")
            elif o[k] != nw[k]:
                out.append(f"{kind}: {k} changed")
    return out


def load_fixtures() -> list[dict]:
    if not FIXTURES_PATH.exists():
        sys.exit(f"no fixture registry at {FIXTURES_PATH}")
    return json.loads(FIXTURES_PATH.read_text())["fixtures"]


def select(fixtures: list[dict], only: list[str] | None, fast_only: bool) -> list[dict]:
    sel = fixtures
    if only:
        names = set(only)
        sel = [f for f in sel if f["name"] in names]
        missing = names - {f["name"] for f in sel}
        if missing:
            sys.exit(f"unknown fixture(s): {', '.join(sorted(missing))}")
    if fast_only:
        sel = [f for f in sel if f.get("fast")]
    if not sel:
        sys.exit("no fixtures selected")
    return sel


def run_stage(stage: dict, workdir: Path, verbose: bool) -> dict:
    """Render one stage. Returns recorded metrics for its output."""
    out = workdir / stage["output"]
    out.parent.mkdir(parents=True, exist_ok=True)
    offsets_path = workdir / stage["dump_offsets"] if stage.get("dump_offsets") else None

    cmd = [sys.executable, "-m", stage["module"]]
    cmd += [str(a).replace("{out}", str(out)) for a in stage["args"]]
    cmd += ["--output", str(out)]
    if offsets_path is not None:
        cmd += ["--dump-offsets", str(offsets_path)]
    if stage.get("cache") == "cold":
        cmd += ["--no-cache"]

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        sys.exit(f"stage '{stage['name']}' failed (exit {proc.returncode})")
    if verbose:
        sys.stderr.write(proc.stdout)

    rec: dict = {
        "name": stage["name"],
        "cache": stage.get("cache", "warm"),
        "output": stage["output"],
        "render_seconds": round(elapsed, 2),
        "file_sha256": sha256_file(out),
    }
    rec.update(probe_audio(out))

    m = CACHE_RE.search(proc.stdout)
    rec["warp_cache"] = {"reused": int(m.group(1)), "total": int(m.group(2))} if m else None
    rec["input_pins"] = collect_input_pins(stage)
    rec["toolchain"] = toolchain_pin()
    if offsets_path is not None and offsets_path.exists():
        rec["offsets"] = json.loads(offsets_path.read_text())
    return rec


def render_fixture(fx: dict, workdir: Path, verbose: bool) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    stages = [run_stage(s, workdir, verbose) for s in fx["stages"]]
    return {"name": fx["name"], "stages": stages}


class ChoicesLogGuard:
    """The renderers append a line to data/mix_choices.jsonl on every run. That
    log is real creative history — regression renders must not
    pollute it, so snapshot and restore around the run."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled and CHOICES_LOG.exists()
        self.backup: Path | None = None

    def __enter__(self):
        if self.enabled:
            self.backup = CHOICES_LOG.with_suffix(".jsonl.regression-bak")
            shutil.copy2(CHOICES_LOG, self.backup)
        return self

    def __exit__(self, *exc):
        if self.enabled and self.backup and self.backup.exists():
            shutil.move(str(self.backup), str(CHOICES_LOG))
        return False


# ----------------------------------------------------------------- commands

def cmd_setup(args) -> int:
    """Create the synthetic audio the fixtures render, and analyse it.

    Separate from `capture` because it is the slow, once-per-machine half: the
    fixtures own their inputs rather than borrowing a project's, so those inputs
    have to be materialised before anything can be rendered. projects/_regression
    is disposable — delete it and run this again.
    """
    gen = ROOT / "scripts" / "regression" / "make_fixture_audio.py"
    cmd = [sys.executable, str(gen)]
    if args.force:
        cmd.append("--force")
    return subprocess.run(cmd, cwd=ROOT).returncode


def cmd_list(args) -> int:
    for fx in load_fixtures():
        base = BASELINE_DIR / f"{fx['name']}.json"
        tag = "fast" if fx.get("fast") else "slow"
        state = "captured" if base.exists() else "NO BASELINE"
        caches = ",".join(s.get("cache", "warm") for s in fx["stages"])
        print(f"  {fx['name']:<32} [{tag:<4}] [{caches:<11}] {state}")
        print(f"      {fx.get('description', '')}")
    return 0


def cmd_capture(args) -> int:
    scratch = Path(args.scratch_dir or _default_scratch())
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    fixtures = select(load_fixtures(), args.only, args.fast)
    failed = False

    with ChoicesLogGuard(not args.pollute_choices_log):
        for fx in fixtures:
            print(f"\n=== capture {fx['name']} ===")
            wd = scratch / fx["name"] / "baseline"
            rec = render_fixture(fx, wd, args.verbose)

            if args.twice:
                print(f"--- {fx['name']}: second run (determinism self-test) ---")
                wd2 = scratch / fx["name"] / "selftest"
                rec2 = render_fixture(fx, wd2, args.verbose)
                for s1, s2 in zip(rec["stages"], rec2["stages"]):
                    same = s1["file_sha256"] == s2["file_sha256"]
                    pcm_same = s1["pcm_sha256"] == s2["pcm_sha256"]
                    mark = "OK  " if same else ("PCM-ONLY" if pcm_same else "FAIL")
                    print(f"  [{mark}] {s1['name']}: file={'match' if same else 'DIFFER'} "
                          f"pcm={'match' if pcm_same else 'DIFFER'}")
                    if not pcm_same:
                        failed = True
                        d = compare_audio(wd / s1["output"], wd2 / s2["output"])
                        print(f"         {json.dumps(d, indent=2)}")
                        if s1.get("cache") == "cold":
                            print("         NOTE: this stage runs with a COLD cache; "
                                  "rubberband is nondeterministic, so this is expected. "
                                  "Mark the fixture tolerance-only.")
                shutil.rmtree(wd2, ignore_errors=True)

            out = BASELINE_DIR / f"{fx['name']}.json"
            rec["captured_with"] = {
                "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                           capture_output=True, text=True).stdout.strip(),
                "git_dirty": bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                                                 capture_output=True, text=True).stdout.strip()),
            }
            rec["audio_kept_at"] = str(wd)
            out.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
            for s in rec["stages"]:
                wc = s.get("warp_cache")
                wcs = f"{wc['reused']}/{wc['total']} cached" if wc else "n/a"
                print(f"  {s['name']:<12} {s['render_seconds']:>7.1f}s  "
                      f"{s['duration_s']:>9.1f}s audio  peak {s['peak_dbfs']:>6.2f} dBFS  "
                      f"{wcs}  sha={s['file_sha256'][:12]}")
            print(f"  -> {out.relative_to(ROOT)}")

    if failed:
        print("\nDETERMINISM SELF-TEST FAILED — do not start the refactor until this is "
              "understood; a nondeterministic baseline cannot prove anything.")
        return 2
    if args.twice:
        print("\nDeterminism self-test passed: the pipeline reproduces itself bit-exactly.")
    return 0


def cmd_check(args) -> int:
    scratch = Path(args.scratch_dir or _default_scratch())
    fixtures = select(load_fixtures(), args.only, args.fast)
    any_fail = False

    with ChoicesLogGuard(not args.pollute_choices_log):
        for fx in fixtures:
            base_path = BASELINE_DIR / f"{fx['name']}.json"
            if not base_path.exists():
                print(f"\n=== {fx['name']}: NO BASELINE (run capture first) ===")
                any_fail = True
                continue
            baseline = json.loads(base_path.read_text())
            print(f"\n=== check {fx['name']} ===")
            wd = scratch / fx["name"] / "check"
            shutil.rmtree(wd, ignore_errors=True)
            new = render_fixture(fx, wd, args.verbose)

            by_name = {s["name"]: s for s in baseline["stages"]}
            for s in new["stages"]:
                b = by_name.get(s["name"])
                if b is None:
                    print(f"  [NEW ] {s['name']}: not in baseline")
                    any_fail = True
                    continue
                any_fail |= report_stage(fx, s, b, wd, baseline, args)
    print()
    if any_fail:
        print("REGRESSION CHECK FAILED")
        return 1
    print("REGRESSION CHECK PASSED — rendered audio is unchanged.")
    return 0


def report_stage(fx: dict, s: dict, b: dict, wd: Path, baseline: dict, args) -> bool:
    """Print one stage's verdict. Returns True on failure."""
    name = s["name"]
    cold = s.get("cache") == "cold"
    failed = False

    # Pinned inputs and cache hits are checked BEFORE the audio, because either of
    # them moving means the render didn't go down the path the baseline recorded —
    # so whatever the audio comparison then says is about the wrong thing.
    tc_old, tc_new = b.get("toolchain"), s.get("toolchain")
    if tc_old and tc_new and tc_old != tc_new:
        print(f"  [FAIL] {name}: the TOOLCHAIN changed since the baseline:")
        for k in sorted(set(tc_old) | set(tc_new)):
            if tc_old.get(k) != tc_new.get(k):
                print(f"         - {k}: {tc_old.get(k)!r} -> {tc_new.get(k)!r}")
        print("         rubberband's output differs across versions and the warp cache")
        print("         records no version. If it was upgraded, or a second machine")
        print("         warmed these entries, the audio changed for that reason and not")
        print("         because of any code change. Render from one toolchain only.")
        failed = True

    moved = diff_pins(b.get("input_pins"), s.get("input_pins"))
    if moved:
        print(f"  [FAIL] {name}: the pinned INPUTS moved, so this run is not comparable:")
        for line in moved:
            print(f"         - {line}")
        print("         The renderer may be innocent. Re-capture the baseline if the")
        print("         input change was intentional.")
        failed = True

    wc_new, wc_old = s.get("warp_cache"), b.get("warp_cache")
    if wc_new and wc_old and wc_new != wc_old:
        print(f"  [FAIL] {name}: warp-cache hits changed "
              f"{wc_old['reused']}/{wc_old['total']} -> {wc_new['reused']}/{wc_new['total']}")
        print("         Fewer hits means tracks were re-stretched live, and rubberband is")
        print("         nondeterministic — so this run cannot prove anything either way.")
        print("         Find the perturbed cache key first; ignore any audio diff below.")
        failed = True

    if s["file_sha256"] == b["file_sha256"]:
        if not failed:
            print(f"  [PASS] {name}: bit-identical ({s['render_seconds']:.1f}s)")
        else:
            print("         (audio itself is bit-identical, for what it's worth)")
        return failed

    pcm_same = s["pcm_sha256"] == b["pcm_sha256"]
    if pcm_same:
        print(f"  [WARN] {name}: samples identical, container bytes differ "
              f"(harmless metadata change)")
        return failed

    print(f"  [FAIL] {name}: rendered audio CHANGED")

    for k in ("frames", "samplerate", "channels", "duration_s"):
        if s[k] != b[k]:
            print(f"         {k}: {b[k]} -> {s[k]}")
    if abs(s["peak"] - b["peak"]) > 0:
        print(f"         peak: {b['peak_dbfs']} -> {s['peak_dbfs']} dBFS")

    if s.get("offsets") != b.get("offsets"):
        print("         !! segment offsets changed (structural, not just audio):")
        ob = {o.get("file"): o.get("abs_start_s") for o in (b.get("offsets") or [])}
        on = {o.get("file"): o.get("abs_start_s") for o in (s.get("offsets") or [])}
        for f in sorted(set(ob) | set(on)):
            if ob.get(f) != on.get(f):
                print(f"            {f}: {ob.get(f)} -> {on.get(f)}")

    # Sample-accurate diff when the baseline render is still on disk.
    base_audio = Path(baseline.get("audio_kept_at", "")) / s["output"]
    new_audio = wd / s["output"]
    if base_audio.exists():
        d = compare_audio(base_audio, new_audio)
        if not d.get("comparable"):
            print(f"         {d['reason']}")
        else:
            print(f"         differing samples : {d['differing_samples']:,} / "
                  f"{d['total_samples']:,}  ({d['differing_pct']}%)")
            print(f"         first divergence  : {d['first_divergence_s']}s")
            print(f"         max |delta|       : {d['max_abs_delta_dbfs']} dBFS "
                  f"at {d['max_delta_at_s']}s")
            print(f"         error vs signal   : {d['snr_db']} dB below")
            if args.tolerance is not None:
                if d["max_abs_delta_dbfs"] <= args.tolerance:
                    print(f"         within --tolerance {args.tolerance} dBFS -> accepted")
                    return False
    else:
        print("         (baseline audio not on disk — localising from the RMS fingerprint)")
        spots = localise_from_fingerprint(b["window_rms"], s["window_rms"], b["window_s"])
        for sp in spots:
            if "note" in sp:
                print(f"            {sp['note']}")
            else:
                print(f"            {sp['t_mmss']} ({sp['t_s']}s): "
                      f"{sp['baseline_rms_dbfs']} -> {sp['new_rms_dbfs']} dBFS")

    if cold and args.tolerance is None:
        print("         NOTE: cold-cache stage — rubberband is nondeterministic here, so an")
        print("               exact match is impossible. Compare with --tolerance instead.")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--only", action="append", help="fixture name (repeatable)")
        p.add_argument("--fast", action="store_true", help="only fixtures marked fast")
        p.add_argument("--scratch-dir", help="where rendered audio goes "
                                             "(default $DJMIX_REGRESSION_SCRATCH or $TMPDIR)")
        p.add_argument("--pollute-choices-log", action="store_true",
                       help="do NOT restore data/mix_choices.jsonl afterwards")
        p.add_argument("-v", "--verbose", action="store_true", help="stream renderer output")

    p = sub.add_parser("setup", help="generate + analyse the synthetic fixture audio "
                                     "(run once per machine, or after cleaning up)")
    p.add_argument("--force", action="store_true", help="regenerate even if present")
    p.set_defaults(func=cmd_setup)

    p = sub.add_parser("list", help="show fixtures and whether they have a baseline")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("capture", help="render fixtures and record the golden master")
    common(p)
    p.add_argument("--twice", action="store_true",
                   help="render each fixture twice and verify it reproduces itself "
                        "(ALWAYS do this before starting a refactor)")
    p.set_defaults(func=cmd_capture)

    p = sub.add_parser("check", help="re-render and compare against the baseline")
    common(p)
    p.add_argument("--tolerance", type=float, metavar="DBFS",
                   help="accept differences whose max |delta| is below this dBFS "
                        "(for cold-cache fixtures, which can never match exactly)")
    p.set_defaults(func=cmd_check)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
