#!/usr/bin/env python3
"""Pre-listening check: find the spots a listener is likely to complain about, before they listen.

    dj-mix ear-check --spec <arc_spec.json>                      # joins; works before the mix is rendered (~1 min per 2 h)
    dj-mix ear-check --spec S --layers L.json --mix master.flac  # are the layers loud enough to hear (after rendering)
    dj-mix ear-check --spec S --join 8 --label abrupt [--note TEXT]  # add a criticised join to the examples (no --label = add as fine)
    dj-mix ear-check --calibrate                                 # how many past complaints the current thresholds catch

How it works: each join is split into "previous track only" and "next track only", the spec's fades and band moves
are applied, and the level of five bands is measured every 0.5 s. Thresholds come from past listening notes
(data/ear_truth.json), which are still few.

  abrupt      the lead (share of loudness) goes from 20% to 80% in 8 s or less
  cluttered   beats at different tempos sit at a similar level (within 8 dB) in the mids or lows for 15 s or more
              (joins labelled "obvious entry" had this shape too)
  inaudible   even in its strongest band, a layer is level with the mix (within 3 dB) for less than 15% of its length

A warning means "listen here", not failure. For a deliberately short cut, write the reason in transitions[k].ear_ok
to silence it. No warning does not prove a good join: "needs a better idea" or "does not fit" cannot be measured.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.signal as ss
import soundfile as sf
from scipy.ndimage import uniform_filter1d

from dj_mix.mix import assemble_beatmatch as ab
from dj_mix.mix import verify_mix as vm

SR, ROOT = ab.SR, ab.ROOT
TRUTH = ROOT / "data/ear_truth.json"
EDGES = [(30, 120), (120, 400), (400, 2000), (2000, 6000), (6000, 16000)]
SOS = [ss.butter(4, b, "band", fs=SR, output="sos") for b in EDGES]
WEIGHT = np.array([1, 1, 1.6, 2, 1.4])[:, None]      # roughly the ear's sensitivity
HAND_S, CLASH_S, LAYER_SHARE = 8.0, 15.0, .15
# Older ear_truth.json files use Japanese labels; they are read as these.
LABEL_ALIASES = {"唐突": "abrupt", "ごちゃつく": "cluttered", "入りが分かりやすい": "obvious entry",
                 "聞こえない": "inaudible", "平坦": "flat"}
db = lambda x: 10 * np.log10(np.maximum(x, 1e-12))


def bands(x, hop=SR // 2):
    n = len(x) // hop
    return np.array([(ss.sosfilt(q, x)[:n * hop].reshape(n, hop) ** 2).mean(1) for q in SOS])


def crossing(share, lo, hi):
    """Seconds from the share last being below lo to it first exceeding hi (0.5 s steps)."""
    a, b = np.flatnonzero(share < lo), np.flatnonzero(share > hi)
    i = a[-1] if len(a) else 0
    b = b[b > i]
    return float((b[0] if len(b) else len(share)) - i) / 2


def locked(ta, tb, mode):
    """Are the beats aligned? If either side has no beat, there is nothing to collide."""
    if mode == "beatmatch" or not ta or not tb:
        return True
    return min(abs(ta / tb / r - 1) for r in (.5, 1, 2)) < .015


def features(A, B, p, e, bar, ta, tb, mode):
    """A, B: per-band level of the previous and next track. p:e is the overlap (0.5 s units)."""
    a, b = (uniform_filter1d(x, 4, axis=1).clip(1e-12) for x in (A, B))
    ref = db(A + B).max()
    s = slice(max(0, p - 4), e + 4)
    la, lb = (WEIGHT * a ** .3).sum(0), (WEIGHT * b ** .3).sum(0)
    near = (np.abs(db(a) - db(b)) < 8) & (db(a + b) > ref - 25)
    return dict(mode=mode, tempo=[ta, tb], overlap_s=(e - p) / 2,
                hand_s=crossing((lb / (la + lb))[s], .2, .8),
                low_hand_bars=round(crossing((b[0] / (a[0] + b[0]))[s], .1, .9) / bar, 1),
                low_both_s=float(near[0, p:e].sum() / 2), mid_both_s=float(near[1:3, p:e].any(0).sum() / 2))


def judge(f):
    out = []
    if f["hand_s"] <= HAND_S:
        out.append(("abrupt", f"the lead changes hands in {f['hand_s']:.1f} s (threshold {HAND_S:.0f} s)"))
    both = max(f["low_both_s"], f["mid_both_s"])
    if both >= CLASH_S and not locked(*f["tempo"], f["mode"]):
        out.append(("cluttered", f"beats at {f['tempo'][0]:.0f} and {f['tempo'][1]:.0f} BPM sound side by side for {both:.0f} s (threshold {CLASH_S:.0f} s)"))
    return out


def join_features(job):
    spec, ks = job
    tl, info = vm.placement(spec)
    adir = ROOT / "projects" / spec["project"] / "analysis"
    gains, out = {}, []

    def gain(i):
        if i not in gains:
            gains[i] = ab.db_to_lin(ab.load_norm(Path(info[i]["path"]), -16.0, 12.0, -1.0)[1])
        return gains[i]

    def tempo(i):
        d = json.loads((adir / (Path(spec["tracks"][i]["file"]).stem + ".json")).read_text())
        return None if (d.get("grid_fit") or {}).get("no_grid") else d.get("tempo_bpm")
    for k in ks:
        r = spec["transitions"][k]
        ov = min(ab.raw_overlap(tl.modes[k], tl.offset[k], tl.lengths[k], tl.offset[k + 1], r.get("xfade_s", 24)),
                 tl.lengths[k], tl.lengths[k + 1])
        a, b = vm.source(k, info, tl), vm.source(k + 1, info, tl)
        pre, post = min(60 * SR, len(a) - ov), min(60 * SR, len(b) - ov)
        two = lambda x, g: np.repeat((x * g)[:, None], 2, 1).astype(np.float32)
        a, b = two(a[len(a) - ov - pre:], gain(k)), two(b[:ov + post], gain(k + 1))
        bpm = tl.local_bpm(k)
        bar = tl.bpb * 60 / bpm
        ab.apply_outgoing_edge(a, r, ov, bar, tl.bpb, bpm, f"{k}->{k+1}", b.copy())
        ab.apply_incoming_edge(b, r, ov, bar, tl.bpb, f"{k}->{k+1}")
        A, B = np.zeros(pre + ov + post, np.float32), np.zeros(pre + ov + post, np.float32)
        A[:pre + ov], B[pre:] = a[:, 0], b[:, 0]
        p = round(pre / SR * 2)
        out.append(dict(join=k, at_s=tl.offset[k + 1] / SR, a=spec["tracks"][k]["file"], b=spec["tracks"][k + 1]["file"],
                        **features(bands(A), bands(B), p, p + round(ov / SR * 2), bar, tempo(k), tempo(k + 1), tl.modes[k])))
    return out


def check_joins(spec, joins=None):
    joins = list(range(len(spec["transitions"]))) if joins is None else joins
    parts = [x.tolist() for x in np.array_split(joins, min(3, len(joins))) if len(x)]   # at most 3 in parallel (RAM)
    if len(parts) == 1:
        return join_features((spec, parts[0]))
    with ProcessPoolExecutor(len(parts)) as ex:
        return [f for part in ex.map(join_features, [(spec, p) for p in parts]) for f in part]


def layer_share(layer, src, mix):
    """Share of time the layer is level with the mix, at the level it really has in the master (from waveform matching)."""
    i = sf.info(str(src))
    s0 = layer.get("source_start_s", 0)
    dur = layer.get("duration_s") or layer["end_s"] - layer["start_s"]
    y, _ = sf.read(str(src), start=int(s0 * i.samplerate), frames=int(min(dur, i.duration - s0) * i.samplerate),
                   dtype="float32", always_2d=True)
    y = y.mean(1)
    if i.samplerate != SR:
        y = ab.soxr.resample(y, i.samplerate, SR)
    if layer.get("hpf_hz"):
        y = ss.sosfilt(ss.butter(4, layer["hpf_hz"], "high", fs=SR, output="sos"), y)
    fi, fo = layer.get("fade", [0, 0])
    t = np.arange(len(y)) / SR
    y = y * np.minimum(1, np.minimum(t / max(fi, .01), np.maximum(dur - t, 0) / max(fo, .01)))
    with sf.SoundFile(str(mix)) as f:
        f.seek(int(layer["start_s"] * SR))
        m = f.read(len(y), dtype="float32", always_2d=True).mean(1)
    y = y[:len(m)]
    c = ss.fftconvolve(m, y[::-1], "full")
    w = int(.05 * SR)
    g = np.abs(c[len(y) - 1 - w:len(y) - 1 + w]).max() / (y @ y + 1e-12)
    a, b = db(bands(y, SR) * g * g), db(bands(m, SR))
    rel = np.where(b > b.max(0) - 35, a - b, -99).max(0)
    return float((rel > -3).mean()), len(rel)


def load_truth():
    rows = json.loads(TRUTH.read_text()) if TRUTH.exists() else []
    return [{**r, "label": LABEL_ALIASES.get(r["label"], r["label"])} for r in rows]


def calibrate(rows):
    """Per threshold: hits, misses, and false alarms on joins without a complaint."""
    res = {}
    for name in ("abrupt", "cluttered"):
        want = lambda r: r["label"] in ((name, "obvious entry") if name == "cluttered" else (name,))
        got = lambda r: any(n == name for n, _ in judge(r))
        res[name] = dict(hit=[r for r in rows if want(r) and got(r)], miss=[r for r in rows if want(r) and not got(r)],
                         false=[r for r in rows if not r["label"] and got(r)], clean=[r for r in rows if not r["label"]])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", type=Path)
    ap.add_argument("--joins", type=int, nargs="+", help="0-based")
    ap.add_argument("--layers", type=Path, help="*_layers.json written by render_overlays.py")
    ap.add_argument("--mix", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--join", type=int, help="join to add to the examples (0-based)")
    ap.add_argument("--label", default="", help="abrupt / cluttered / obvious entry / any other wording")
    ap.add_argument("--note", default="")
    ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args()
    a.label = LABEL_ALIASES.get(a.label, a.label)
    from dj_mix import gate
    gate.enter(heavy=True)
    nm = lambda s: Path(s).stem.split(". ", 1)[-1][:34]
    if a.calibrate:
        for k, v in calibrate(load_truth()).items():
            print(f"{k}: caught {len(v['hit'])} of {len(v['hit']) + len(v['miss'])} complaints / {len(v['false'])} false alarms on {len(v['clean'])} joins without one")
            for w, t in (("miss", "missed"), ("false", "false alarm")):
                for r in v[w]:
                    print(f"    {t}: {r['mix']} {nm(r['a'])} → {nm(r['b'])}")
        return
    if not a.spec:
        ap.error("--spec is required")
    spec = json.loads(a.spec.read_text())
    if a.join is not None:
        f = check_joins(spec, [a.join])[0]
        mix = f"{spec['project']} {spec.get('version', '')}".strip()
        rows = [r for r in load_truth() if (r["mix"], r["a"], r["b"]) != (mix, f["a"], f["b"])]
        rows.append(dict(mix=mix, label=a.label, note=a.note, **{k: v for k, v in f.items() if k not in ("join", "at_s")}))
        TRUTH.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n")
        print(f"added to the examples: {nm(f['a'])} → {nm(f['b'])} [{a.label or 'fine'}] check says: {judge(f) or 'nothing'}")
        return
    fs = check_joins(spec, a.joins)
    found = 0
    for f in fs:
        ok = spec["transitions"][f["join"]].get("ear_ok")
        for name, why in judge(f):
            t = int(f["at_s"])
            print(f"{'accepted' if ok else 'WARNING'} join {f['join']:2d} {t//3600}:{t//60%60:02d}:{t%60:02d} \"{name}\" {nm(f['a'])} → {nm(f['b'])}: {why}" + (f" / {ok}" if ok else ""))
            found += not ok
    snap = [f for f in fs if f["mode"] == "beatmatch" and f["low_hand_bars"] <= 2]
    if snap:
        print(f"note: the low end changes hands within 2 bars on {len(snap)}/{len(fs)} joins. To melt it, set \"ladder\": true in band_swap.low")
    if a.layers:
        if not a.mix:
            ap.error("--layers needs --mix (the master)")
        proj = ROOT / "projects" / spec["project"]
        for L in json.loads(a.layers.read_text())["layers"]:
            src = next(iter((proj / "tracks").rglob(ab_glob(L["track"]))), None)
            if src is None:
                print(f"cannot check: no source file for layer {L['id']}")
                continue
            share, n = layer_share(L, src, a.mix)
            if share < LAYER_SHARE:
                t = int(L["start_s"])
                print(f"WARNING layer {L['id']} {t//3600}:{t//60%60:02d}:{t%60:02d} \"inaudible\": level with the mix for {share*n:.0f}/{n} s (threshold {LAYER_SHARE:.0%})")
                found += 1
    print(f"{found} warning(s)" + (". Fix them, or write the reason in transitions[k].ear_ok if deliberate" if found else " (not proof that the joins are good)"))
    if a.json:
        a.json.write_text(json.dumps([dict(f, warn=judge(f)) for f in fs], ensure_ascii=False, indent=1))


def ab_glob(name):
    """Stop [ ] and the like from acting as wildcards in rglob."""
    import glob
    return glob.escape(name)


if __name__ == "__main__":
    main()
