"""Hands-on DJ moves: the gestures a filter/fade vocabulary cannot express.

The existing dsp.py covers what a mixer's faders and EQ do — level curves,
filters, band handoffs, a delay throw. This module covers the things a DJ does
with the PLATTER and with send effects: braking the record, spinning it back,
throwing a reverb tail, freezing a chord, stuttering a slice, dropping to
silence, ducking one track under another's kick, and shifting pitch.

Every function here except `loop_tail` is LENGTH-PRESERVING by construction. That
is deliberate: the assembler's placement math (master grid, cumulative offsets)
is fixed before any of this runs, so a move that changed a segment's length would
desynchronise everything after it. A brake therefore does not extend the segment
— it covers less source material in the same time, which is exactly what a real
turntable brake does.

`loop_tail` is the exception and is documented as such: it MAKES material, so it
has to be applied before placement, not inside the join.
"""
from __future__ import annotations

import numpy as np

from .dsp import biquad_filter, db_to_lin


def _resample_at(src: np.ndarray, read_pos: np.ndarray) -> np.ndarray:
    """Linear-interpolate `src` at arbitrary fractional read positions."""
    n = len(src)
    pos = np.clip(read_pos, 0.0, n - 1.001)
    i0 = pos.astype(np.int64)
    frac = (pos - i0)[:, None]
    return (src[i0] * (1.0 - frac) + src[i0 + 1] * frac).astype(np.float32)


def tape_stop(seg: np.ndarray, sr: int, dur_s: float, *,
              curve: float = 2.0, end_gain_db: float = -60.0) -> np.ndarray:
    """Motor cut: playback slows to a halt over the LAST `dur_s` of `seg`.

    Pitch and tempo fall together (one read pointer decelerating), which is what
    makes it read as a machine stopping rather than a fade. `curve` > 1 holds
    speed longer and then drops fast — the characteristic shape of a real platter,
    which loses most of its speed at the very end. Output length is unchanged: the
    brake covers less source, it does not stretch the segment.
    """
    n = int(dur_s * sr)
    if n <= 1 or n > len(seg):
        return seg
    out = np.array(seg, copy=True)
    start = len(seg) - n
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    rate = np.clip(1.0 - t ** (1.0 / curve), 0.0, 1.0)   # 1 -> 0, slow at the end
    read = start + np.cumsum(rate)
    braked = _resample_at(seg, read)
    # The platter also loses output as the head slows; without this the last
    # sample sits at whatever DC the interpolation lands on and clicks.
    gain = np.linspace(1.0, db_to_lin(end_gain_db), n, dtype=np.float32)
    out[start:] = braked * gain[:, None]
    return out


def backspin(seg: np.ndarray, sr: int, dur_s: float, *,
             accel: float = 3.0, gain_db: float = -3.0) -> np.ndarray:
    """Pull the record backwards, accelerating, over the last `dur_s`.

    Reads backwards from the point the spin starts, speeding up as it goes, so the
    material rewinds into a rising whoosh. Classic way to end a phrase hard before
    the next track lands on the downbeat.
    """
    n = int(dur_s * sr)
    if n <= 1 or n > len(seg):
        return seg
    out = np.array(seg, copy=True)
    start = len(seg) - n
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    rate = 1.0 + accel * t                      # backwards, faster and faster
    read = start - np.cumsum(rate)
    out[start:] = _resample_at(seg, read) * db_to_lin(gain_db)
    return out


def _schroeder_reverb(x: np.ndarray, sr: int, decay_s: float,
                       damp_hz: float = 6000.0) -> np.ndarray:
    """Small deterministic reverb: 4 parallel combs into 2 series allpasses.

    Not a convolution IR — the point is a controllable tail for throws and
    freezes, not a room simulation. Prime-ish delay lengths avoid the metallic
    ring that equal spacing produces.
    """
    comb_ms = (29.7, 37.1, 41.1, 43.7)
    allpass_ms = (5.0, 1.7)
    mono = x.mean(axis=1) if x.ndim > 1 else x
    acc = np.zeros(len(mono), dtype=np.float64)
    for ms in comb_ms:
        d = max(1, int(sr * ms / 1000.0))
        g = 10.0 ** (-3.0 * (d / sr) / max(decay_s, 1e-3))   # -60 dB over decay_s
        buf = np.zeros(len(mono), dtype=np.float64)
        # direct-form comb; the loop is over delay blocks, not samples
        buf[:] = mono
        for start in range(d, len(mono), d):
            end = min(start + d, len(mono))
            buf[start:end] += g * buf[start - d:end - d]
        acc += buf
    acc /= len(comb_ms)
    for ms in allpass_ms:
        d = max(1, int(sr * ms / 1000.0))
        g = 0.7
        out = np.copy(acc)
        for start in range(d, len(acc), d):
            end = min(start + d, len(acc))
            out[start:end] = acc[start:end] + g * out[start - d:end - d]
        acc = out - g * np.concatenate([np.zeros(d), acc[:-d]])
    wet = np.repeat(acc[:, None], 2, axis=1).astype(np.float32)
    if damp_hz:
        wet = biquad_filter(wet, sr, btype="lowpass", cutoff_hz=damp_hz,
                            slope_db_oct=12, zerophase=False)
    return wet


def reverb_throw(seg: np.ndarray, sr: int, *, at_frac: float = 0.85,
                 source_s: float = 0.5, decay_s: float = 3.0,
                 wet_db: float = -8.0, damp_hz: float = 6000.0,
                 kill_dry: bool = False) -> np.ndarray:
    """Grab a short slice and throw it into a reverb tail that rings on.

    The DJ move: hit the send on the last chord/hit of a phrase so it blooms while
    the source drops away. `kill_dry` mutes the dry signal from the throw point on
    — the "everything vanishes into the tail" version.
    """
    n = len(seg)
    at = int(np.clip(at_frac, 0.0, 1.0) * n)
    src_n = min(int(source_s * sr), max(1, n - at))
    if at >= n or src_n < 1:
        return seg
    out = np.array(seg, copy=True)
    if kill_dry:
        fade = np.linspace(1.0, 0.0, min(int(0.05 * sr), n - at), dtype=np.float32)
        out[at:at + len(fade)] *= fade[:, None]
        out[at + len(fade):] = 0.0
    tail_n = n - at
    src = seg[at:at + src_n]
    padded = np.concatenate([src, np.zeros((tail_n, seg.shape[1]), dtype=np.float32)])
    wet = _schroeder_reverb(padded, sr, decay_s, damp_hz)[:tail_n]
    out[at:at + tail_n] += (wet * db_to_lin(wet_db)).astype(np.float32)
    return out


def reverb_freeze(seg: np.ndarray, sr: int, *, at_frac: float = 0.7,
                  source_s: float = 0.3, hold_s: float = 4.0,
                  decay_s: float = 6.0, wet_db: float = -6.0,
                  kill_dry: bool = True) -> np.ndarray:
    """Freeze a slice into a sustained pad that holds, then decays.

    Same idea as a throw but the grabbed slice is re-injected repeatedly for
    `hold_s`, so the tail sustains instead of falling away immediately — the
    "infinite reverb" pad you park under a breakdown.
    """
    n = len(seg)
    at = int(np.clip(at_frac, 0.0, 1.0) * n)
    src_n = min(int(source_s * sr), max(1, n - at))
    if at >= n or src_n < 1:
        return seg
    out = np.array(seg, copy=True)
    if kill_dry:
        fade = np.linspace(1.0, 0.0, min(int(0.08 * sr), n - at), dtype=np.float32)
        out[at:at + len(fade)] *= fade[:, None]
        out[at + len(fade):] = 0.0
    tail_n = n - at
    src = seg[at:at + src_n]
    hold_n = min(int(hold_s * sr), tail_n)
    drive = np.zeros((tail_n, seg.shape[1]), dtype=np.float32)
    step = max(1, src_n // 2)                      # overlap the re-injections
    for pos in range(0, hold_n, step):
        end = min(pos + src_n, tail_n)
        drive[pos:end] += src[:end - pos] * 0.5
    wet = _schroeder_reverb(drive, sr, decay_s, 6000.0)[:tail_n]
    out[at:at + tail_n] += (wet * db_to_lin(wet_db)).astype(np.float32)
    return out


def silence_drop(seg: np.ndarray, sr: int, *, at_frac: float = 0.9,
                 dur_s: float = 0.5, fade_ms: float = 8.0) -> np.ndarray:
    """Cut everything for a moment. The oldest trick there is, and still the most
    effective way to make the next downbeat land — the ear fills the gap.

    Short fades on both edges because a hard sample-level cut clicks.
    """
    n = len(seg)
    at = int(np.clip(at_frac, 0.0, 1.0) * n)
    gap = min(int(dur_s * sr), n - at)
    if gap <= 0:
        return seg
    out = np.array(seg, copy=True)
    f = max(1, int(fade_ms * sr / 1000.0))
    f = min(f, gap // 2)
    if f > 0:
        out[at:at + f] *= np.linspace(1.0, 0.0, f, dtype=np.float32)[:, None]
        out[at + gap - f:at + gap] *= np.linspace(0.0, 1.0, f, dtype=np.float32)[:, None]
    out[at + f:at + gap - f] = 0.0
    return out


def beat_repeat(seg: np.ndarray, sr: int, *, at_frac: float = 0.8,
                slice_s: float = 0.25, repeats: int = 4,
                decay_db: float = 0.0, shrink: bool = False) -> np.ndarray:
    """Stutter: grab one slice and machine-gun it in place.

    `shrink=True` halves the slice each time (the accelerating roll that collapses
    into the drop); otherwise every repeat is the same length. `decay_db` fades
    successive repeats if you want it to duck away rather than hammer.
    """
    n = len(seg)
    at = int(np.clip(at_frac, 0.0, 1.0) * n)
    sl = int(slice_s * sr)
    if sl < 2 or at + sl > n:
        return seg
    out = np.array(seg, copy=True)
    src = seg[at:at + sl]
    pos, cur, i = at, sl, 0
    while i < repeats and pos < n:
        end = min(pos + cur, n)
        g = db_to_lin(decay_db * i)
        out[pos:end] = src[:end - pos] * g
        pos += cur
        i += 1
        if shrink and cur > sr // 100:
            cur = max(sr // 100, cur // 2)
    return out


def sidechain_duck(target: np.ndarray, trigger: np.ndarray, sr: int, *,
                   depth_db: float = -6.0, attack_ms: float = 5.0,
                   release_ms: float = 180.0, trigger_hpf: float | None = None,
                   trigger_lpf: float | None = 150.0) -> np.ndarray:
    """Duck `target` in time with `trigger`'s kick, the way a mix bus sidechain does.

    Used at a join so the outgoing track breathes around the incoming kick instead
    of the two low ends fighting — the single most common cause of a muddy
    overlap. The detector is low-passed by default so it follows the kick and not
    the whole track.
    """
    n = min(len(target), len(trigger))
    if n < 2:
        return target
    det = trigger[:n]
    if trigger_lpf:
        det = biquad_filter(det, sr, btype="lowpass", cutoff_hz=trigger_lpf,
                            slope_db_oct=24, zerophase=False)
    if trigger_hpf:
        det = biquad_filter(det, sr, btype="highpass", cutoff_hz=trigger_hpf,
                            slope_db_oct=24, zerophase=False)
    env = np.abs(det).max(axis=1).astype(np.float64)

    # One-pole follower, asymmetric: fast to duck, slow to recover.
    a_att = np.exp(-1.0 / max(1.0, attack_ms * sr / 1000.0))
    a_rel = np.exp(-1.0 / max(1.0, release_ms * sr / 1000.0))
    smooth = np.empty(n)
    acc = 0.0
    for i in range(n):
        v = env[i]
        a = a_att if v > acc else a_rel
        acc = a * acc + (1.0 - a) * v
        smooth[i] = acc
    peak = smooth.max()
    if peak <= 1e-9:
        return target
    duck = 1.0 + (db_to_lin(depth_db) - 1.0) * (smooth / peak)
    out = np.array(target, copy=True)
    out[:n] = (out[:n] * duck[:, None]).astype(np.float32)
    return out


def pitch_shift(seg: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    """Shift pitch without changing length (rubberband, already a dependency).

    For harmonic mixing: nudge an incoming track a semitone or two so a clashing
    key lines up. Length is preserved, so placement is untouched.

    NOTE: rubberband is nondeterministic run to run (measured: isolated spikes to
    around -3.9 dBFS between identical runs), and unlike the main track warps this
    call is NOT cached — so a join using this knob will not render bit-identically
    twice. That is fine for auditioning; be aware of it before using the render
    regression harness on a spec that sets it.
    """
    if abs(semitones) < 1e-6:
        return seg
    import pyrubberband as pyrb
    return pyrb.pitch_shift(seg, sr, semitones).astype(np.float32)


def loop_tail(audio: np.ndarray, sr: int, *, loop_s: float, times: int,
              crossfade_ms: float = 20.0, preroll: bool = False) -> np.ndarray:
    """Repeat the last `loop_s` of a track `times` extra times. LENGTHENS the audio.

    The reloop: hold on the last phrase to stretch a section out before handing
    over. Because this MAKES material it must run before the timeline is placed —
    it is applied at load time (like b_entry_bar / a_trim_bar), not inside a join,
    or every downstream offset would be wrong.

    preroll=False (legacy): each seam is a fade-out of the end + fade-in of the
    start (sin^2/cos^2, NOT overlapped) - a short dip; fine for 20 ms, audible
    as a hole if made long.
    preroll=True: a real overlapped equal-power
    crossfade ending on the seam: the last `crossfade_ms` of every pass
    fade out (cos) while the audio that precedes the loop start in the source
    (audio[-n-xf:-n], i.e. the true lead-in of the loop's first bar) fades in
    (sin), so at the seam the signal is already the loop start's own pre-roll and
    continues straight into it. Length is unchanged (grid stays exact). Use with
    a ~1 beat crossfade (assemble_beatmatch a_loop.crossfade_beats).
    Set crossfade_ms to 0 for a hard, deliberately audible cut.
    """
    n = int(loop_s * sr)
    if n < 2 or times < 1 or n > len(audio):
        return audio
    body = audio[-n:]
    if preroll:
        xf = min(int(crossfade_ms * sr / 1000.0), n // 4, len(audio) - n)
        out = [np.array(audio, copy=True)]
        if xf > 0:
            t = np.linspace(0.0, np.pi / 2, xf, dtype=np.float32)
            fo, fi = np.cos(t)[:, None], np.sin(t)[:, None]
            pre = audio[-n - xf:-n]
        for k in range(times):
            if xf > 0:
                out[-1][-xf:] = out[-1][-xf:] * fo + pre * fi
            out.append(np.array(body, copy=True))
        return np.concatenate(out).astype(np.float32)
    xf = min(int(crossfade_ms * sr / 1000.0), n // 4)
    pieces = [audio]
    for _ in range(times):
        piece = np.array(body, copy=True)
        if xf > 0:
            t = np.linspace(0.0, np.pi / 2, xf, dtype=np.float32)
            piece[:xf] *= (np.sin(t) ** 2)[:, None]
            pieces[-1] = np.array(pieces[-1], copy=True)
            pieces[-1][-xf:] *= (np.cos(t) ** 2)[:, None]
        pieces.append(piece)
    return np.concatenate(pieces).astype(np.float32)
