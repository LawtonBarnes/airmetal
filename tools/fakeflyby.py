#!/usr/bin/env python3
"""Render a fake flyby to a WAV with AIR METAL's flyover synth (audio.py).

Straight-line pass:
  fakeflyby.py out.wav --kind jet --type B738 --alt 4250 --gs 280 --miss 0.3
    --alt      feet above the shop
    --gs       ground speed, knots
    --miss     closest horizontal distance from the shop, NM (0 = straight over)
    --seconds  length; the plane is overhead (closest) at the middle

Replay a real pass AMBIENCE recorded (same geometry, same 80 s window, so the
two files line up for A/B listening and spectrograms):
  fakeflyby.py out.wav --replay 154254_N797P_S76.json [--type S76]

--bed DB adds outdoor-style background noise DB below full scale (try 50),
--range / --volume match settings.ini [audio].
"""
import argparse, math, os, sys, wave

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import audio  # noqa: E402

FT = 0.3048


def straight(a):
    v = a.gs * audio.M_PER_NM / 3600
    tc = a.seconds / 2
    return lambda t: (v * (t - tc), a.alt * FT, a.miss * audio.M_PER_NM)


def replay(path):
    import json
    m = json.load(open(path))
    lat0, lon0 = m["shop"]
    pts = sorted(m["path"], key=lambda p: p["t"])
    t = np.array([p["t"] for p in pts])
    # local metres: x east, y up (from slant & ground distance), z north
    x = np.array([(p["lon"] - lon0) * 111320 * math.cos(math.radians(lat0)) for p in pts])
    z = np.array([(p["lat"] - lat0) * 110540 for p in pts])
    y = np.array([math.sqrt(max(p["slant_nm"] ** 2 - p["dist_nm"] ** 2, 0)) * audio.M_PER_NM for p in pts])
    kind = audio.kind_for(m["category"], m["type"])
    return (lambda tt: (np.interp(tt, t, x), np.interp(tt, t, y), np.interp(tt, t, z))), kind, m["type"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--kind", default="jet")
    ap.add_argument("--type", default="")
    ap.add_argument("--alt", type=float, default=4250)
    ap.add_argument("--gs", type=float, default=280)
    ap.add_argument("--miss", type=float, default=0.3)
    ap.add_argument("--seconds", type=float, default=80)
    ap.add_argument("--replay")
    ap.add_argument("--range", type=float, default=4.0)
    ap.add_argument("--volume", type=float, default=0.8)
    ap.add_argument("--bed", type=float)
    a = ap.parse_args()
    if a.replay:
        pos, kind, actype = replay(a.replay)
        actype = a.type or actype
        a.seconds = 80
    else:
        pos, kind, actype = straight(a), a.kind, a.type
    fly = audio.Flyover(a.range, a.volume)
    fly.set_aircraft(kind, actype)
    fly.fade = 1.0
    n = int(audio.RATE * audio.CHUNK_SEC)
    # history starts a minute early so the delayed sound is there from t=0
    for tt in np.arange(-60, a.seconds, 0.2):
        fly.add_position(tt, pos(tt))
    out = []
    t = 0.0
    while t < a.seconds:
        out.append(fly.render(t, n))
        t += audio.CHUNK_SEC
    y = np.concatenate(out)
    if a.bed:
        rng = np.random.default_rng(1)
        bed = audio._noise(len(y), lambda f: f ** -0.5 * audio._band(40, 6000, f), rng)
        y = y + bed / np.sqrt(np.mean(bed ** 2)) * 10 ** (-a.bed / 20)
    pcm = (np.clip(y, -1, 1) * 32767).astype(np.int16)
    with wave.open(a.out, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(audio.RATE)
        w.writeframes(np.repeat(pcm[:, None], 2, axis=1).tobytes())
    print(f"{a.out}: {kind} {actype or ''} {len(y) / audio.RATE:.0f} s, peak {20 * math.log10(np.abs(y).max() + 1e-9):.1f} dBFS")


if __name__ == "__main__":
    main()
