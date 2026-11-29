"""AIR METAL's flyover sound: what the aircraft being ridden would sound like
standing outside the Metal Shop.

  jet    -- roar + sub rumble + a fan whine that only shows up close
  heli   -- blade thump at the type's blade-pass rate (A7)
  prop   -- a propeller buzz (A1 LIGHT, B4 ultralight)
  (none) -- gliders, balloons, drones, ground vehicles

Benchmarked 2026-11-29 against 238 real flybys AMBIENCE recorded outdoors
at the shop (22 measured in detail). The physics that make it sound real:

  * SOUND IS LATE. What you hear now left the aircraft when it was
    distance / 343 m/s ago -- about 5.4 s per NM. The loudest moment comes
    after the plane has passed overhead. We keep the camera's recent path
    and solve for that emission time every update.
  * LOG FADE. Level falls 6 dB per doubling of distance (inverse square),
    LOUDEST_NM = full volume. A Southwest 737 at 0.9 NM / 4,250 ft came up
    ~13 dB over the yard's background and sank back into it around 3.5 NM,
    so range_nm (the edge where it's gone) is ~4 NM.
  * DOPPLER. Pitch is c / (c + radial speed): up on approach, sliding down
    as it goes away. A 280 kt jet drops more than an octave across a pass,
    the S-76 at ~130 kt went from ~24 to ~17 blade thumps a second.
  * DISTANCE MUFFLES. Air soaks up the highs: far planes are a dull
    rumble, the hiss and whine arrive only when they're close.
  * JETS ARE LOUDER BEHIND. The exhaust roar points aft, so the tail end of
    a pass hangs on longer than the build-up (it did in nearly every
    recording).

Everything is synthesized with numpy, streamed to pygame's mixer in short
chunks so pitch, filter and level can change continuously. Renderer-only
use (no pygame) is what tools/fakeflyby.py does.
"""
import math
from collections import deque

import numpy as np

RATE = 44100
C_MS = 343.0
M_PER_NM = 1852.0
LOUDEST_NM = 0.4          # full volume at or inside this slant range
CHUNK_SEC = 0.12
HISTORY_SEC = 60.0        # covers the sound delay out past 10 NM
FADE_DB = 9.0             # the last stretch before range_nm fades smoothly to nothing
SWITCH_JUMP_M = 1500.0    # camera moved this far in one update = a different aircraft

SILENT = {"B1", "B2", "B6", "C1", "C2", "C3"}
PROP = {"A1", "B4"}
HELI = {"A7"}
# Jets in A1 (light) are bizjets like the Phenom 100/300 -- still jets.
LIGHT_JETS = {"E50P", "E55P", "C510", "C525", "C25A", "C25B", "C25C", "C25M", "SF50", "HDJT", "EA50", "PRM1"}
# Source level vs. a 737 at the same distance (dB), from the benchmarks.
SOURCE_DB = {"jet": 0.0, "heavy": 3.0, "heli": -3.0, "prop": -10.0}
# Blade-pass rate (thumps/s) by type: main rotor rpm x blades.
BLADE_HZ = {"B06": 13.1, "B407": 13.8 * 2, "B429": 6.6 * 4, "AS50": 6.5 * 3, "EC30": 6.5 * 3,
            "EC35": 6.5 * 4, "EC45": 5.9 * 4, "S76": 5.4 * 4, "A109": 6.4 * 4, "A139": 5.4 * 5,
            "R44": 6.7 * 2, "R66": 6.7 * 2, "H60": 4.3 * 4}
# Prop blade-pass (Hz): rpm/60 x blades.
PROP_HZ = {"C172": 2400 / 60 * 2, "C182": 2400 / 60 * 2, "SR22": 2500 / 60 * 3, "PA28": 2400 / 60 * 2,
           "PC12": 1700 / 60 * 4, "B350": 1700 / 60 * 4, "BE20": 1700 / 60 * 3, "C208": 1900 / 60 * 3,
           "C82S": 2400 / 60 * 3}


def kind_for(category, actype=""):
    if category in HELI:
        return "heli"
    if category in PROP and actype not in LIGHT_JETS:
        return "prop"
    if category in SILENT:
        return None
    if category == "A5":
        return "heavy"
    return "jet"


# -- geometry --------------------------------------------------------------

class Listener:
    """Remembers where the aircraft has been (metres from the shop) and
    answers: what's arriving at the shop's ears right now?"""

    def __init__(self):
        self.hist = deque()

    def reset(self):
        self.hist.clear()

    def add(self, t, pos):
        p = np.asarray(pos, float)
        if self.hist and np.linalg.norm(p - self.hist[-1][1]) > SWITCH_JUMP_M:
            self.hist.clear()
        self.hist.append((t, p))
        while self.hist and t - self.hist[0][0] > HISTORY_SEC:
            self.hist.popleft()

    def _at(self, te):
        h = self.hist
        if te <= h[0][0]:
            return h[0][1]
        for i in range(len(h) - 1, 0, -1):
            if h[i - 1][0] <= te:
                (t0, p0), (t1, p1) = h[i - 1], h[i]
                a = 0.0 if t1 == t0 else (te - t0) / (t1 - t0)
                return p0 + (p1 - p0) * a
        return h[-1][1]

    def heard(self, now):
        """(distance at emission m, Doppler factor, aft-ness -1..1,
        elevation angle rad) or None. Positions are (x, up, z)."""
        if len(self.hist) < 2:
            return None
        te = now
        for _ in range(6):                       # converges in 3-4
            te = now - np.linalg.norm(self._at(te)) / C_MS
        te = max(te, self.hist[0][0])
        p = self._at(te)
        dt = 0.5
        v = (self._at(te + dt / 2) - self._at(te - dt / 2)) / dt
        d = max(np.linalg.norm(p), 1.0)
        v_r = float(np.dot(v, p) / d)            # + = going away
        doppler = C_MS / (C_MS + max(-0.8 * C_MS, v_r))
        sp = np.linalg.norm(v)
        aft = float(np.dot(v, p) / (d * sp)) if sp > 1 else 0.0   # 1 = we're behind it
        elev = math.asin(max(-1.0, min(1.0, p[1] / d)))
        return d, doppler, aft, elev


def level_db(d_m, kind, aft, range_nm):
    """Gain in dB (0 = full scale) for a source heard from d_m away."""
    d_nm = max(d_m / M_PER_NM, LOUDEST_NM)
    db = -20 * math.log10(d_nm / LOUDEST_NM) + SOURCE_DB.get(kind, 0.0)
    if kind in ("jet", "heavy"):
        db += 2.0 * aft                        # exhaust roar points aft
    edge = -20 * math.log10(range_nm / LOUDEST_NM)
    if db < edge + FADE_DB:                    # ease the last few dB down to nothing
        x = max(0.0, (db - edge) / FADE_DB)
        db += 20 * math.log10(max(x * x * (3 - 2 * x), 1e-4))
    return db


LOW_SKY_DB = {  # (low layer, high layer) loss with the aircraft on the horizon
    "jet": (16.0, 22.0), "heavy": (16.0, 22.0), "heli": (4.0, 18.0), "prop": (8.0, 22.0)}


def low_sky_db(elev, kind, layer):
    """Extra loss as the aircraft drops toward the horizon: the sound skims
    the ground, trees and houses. Hits the mid/high layer hard, the low
    rumble/thump barely -- in the recordings jets faded out within ~20 s of
    passing while helicopter thump carried a full minute."""
    k = LOW_SKY_DB.get(kind, (8.0, 22.0))[layer == "high"]
    return -k * (1.0 - math.sin(max(0.0, elev)))


def cutoff_hz(d_m):
    """Air absorption as a low-pass: ~9 kHz overhead at 0.4 NM, ~1.2 kHz at 4 NM."""
    d_nm = max(d_m / M_PER_NM, 0.2)
    return float(np.clip(3600 / d_nm, 600, 12000))


# -- synthesis -------------------------------------------------------------

def _noise(n, shape, rng):
    """Periodic noise of n samples whose amplitude spectrum is shape(f)."""
    f = np.fft.rfftfreq(n, 1 / RATE)
    amp = shape(np.maximum(f, 1.0))
    amp[0] = 0.0
    x = np.fft.irfft(amp * np.exp(2j * np.pi * rng.random(len(f))), n)
    return x / np.abs(x).max()


def _band(lo, hi, f):
    return 1 / np.sqrt(1 + (lo / f) ** 4) / np.sqrt(1 + (f / hi) ** 4)


def _onepole(x, a, s, block=64):
    """y[n] = y[n-1] + a (x[n] - y[n-1]), vectorised in short blocks (no scipy
    on the Pis): within a block y[k] = b^(k+1) s + a b^k cumsum(x[j] b^-j)."""
    b = 1.0 - a
    k = np.arange(block)
    bk, binv = b ** k, b ** -k
    y = np.empty_like(x)
    for i in range(0, len(x), block):
        xs = x[i:i + block]
        m = len(xs)
        ys = b * bk[:m] * s + a * bk[:m] * np.cumsum(xs * binv[:m])
        y[i:i + m] = ys
        s = ys[-1]
    return y, s


class Synth:
    """One continuous voice. render(n, ...) returns n float samples; pitch
    (Doppler), low-pass and gain glide from the last call's values to the
    new ones across the chunk, so nothing clicks or zips."""

    def __init__(self, seed=7):
        rng = np.random.default_rng(seed)
        n = RATE * 8
        # Roar: broad, sloping, the body of a jet; read faster/slower for Doppler.
        self.roar = _noise(n, lambda f: f ** -0.6 * _band(40, 2500, f), rng)
        self.hiss = _noise(n, lambda f: _band(1500, 9000, f), rng)
        self.rumble = _noise(n, lambda f: _band(25, 80, f), rng)
        self.turb = _noise(n, lambda f: f ** -0.5 * _band(200, 4000, f), rng)
        self.slap = _noise(n, lambda f: _band(250, 1400, f), rng)
        self.n = n
        self.pos = 0.0        # read position in the noise tables (samples)
        self.phase = 0.0      # blade / prop / whine phase (cycles)
        self.lp = [0.0, 0.0]  # two one-pole low-pass states
        self.last = None      # (gain, doppler, cutoff)
        # One heli blade thump, 40 ms long: a ~75 Hz body over a ~40 Hz punch.
        k = np.linspace(0, 1, 2048, endpoint=False)
        self.pulse = (np.sin(2 * np.pi * 3.0 * k) * np.exp(-k / 0.10)
                      + 0.9 * np.sin(2 * np.pi * 1.6 * k) * np.exp(-k / 0.16))

    def _read(self, table, idx):
        i = np.floor(idx).astype(int)
        a = idx - i
        return table[i % self.n] * (1 - a) + table[(i + 1) % self.n] * a

    def render(self, n, kind, actype, g_low, g_high, doppler, cutoff):
        """g_low scales the rumble/thump layer, g_high the roar/slap/whine."""
        if self.last is None:
            self.last = (g_low, g_high, doppler, cutoff)
        l0, h0, r0, c0 = self.last
        self.last = (g_low, g_high, doppler, cutoff)
        ramp = np.arange(1, n + 1) / n
        gl = l0 + (g_low - l0) * ramp
        gh = h0 + (g_high - h0) * ramp
        r = r0 + (doppler - r0) * ramp
        idx = self.pos + np.cumsum(r)
        self.pos = float(idx[-1] % self.n)
        if kind in ("jet", "heavy"):
            whine_hz = 2100.0 if kind == "jet" else 1500.0
            ph = self.phase + np.cumsum(r * whine_hz / RATE)
            whine = (np.sin(2 * np.pi * ph) + 0.5 * np.sin(2 * np.pi * 1.5 * ph + 1)) * 0.05
            lo = 0.8 * self._read(self.rumble, idx)
            hi = 0.7 * self._read(self.roar, idx) + 0.25 * self._read(self.hiss, idx) + whine
        elif kind == "heli":
            bhz = BLADE_HZ.get(actype, 20.0)
            ph = self.phase + np.cumsum(r * bhz / RATE)
            cyc = ph % 1.0
            # every other blade a touch weaker: thump-thump
            w = np.where(np.floor(ph) % 2 == 0, 1.0, 0.8)
            # pulse is drawn over 1/bhz s; stretch so its shape stays ~40 ms long
            k = np.clip((cyc / bhz) / 0.040, 0, 0.999)
            since = cyc / bhz                     # seconds since this blade's thump
            lo = self.pulse[(k * 2048).astype(int)] * w * (since < 0.040) + 0.3 * self._read(self.rumble, idx)
            hi = 0.6 * self._read(self.slap, idx) * np.exp(-since / 0.010) * w + 0.25 * self._read(self.turb, idx)
        elif kind == "prop":
            phz = PROP_HZ.get(actype, 80.0)
            ph = self.phase + np.cumsum(r * phz / RATE)
            saw = 2 * (ph % 1.0) - 1
            lo = 0.6 * np.sin(np.pi * ph)        # engine firing, an octave under the blades
            hi = 0.5 * saw + 0.2 * self._read(self.turb, idx)
        else:
            ph = np.array([self.phase])
            lo = hi = np.zeros(n)
        self.phase = float(ph[-1] % 1024.0)
        x = lo * gl + hi * gh
        # Air absorption: two one-pole low-passes at this chunk's cutoff.
        a = 1 - math.exp(-2 * math.pi * 0.5 * (c0 + cutoff) / RATE)
        y, self.lp[0] = _onepole(x, a, self.lp[0])
        y, self.lp[1] = _onepole(y, a, self.lp[1])
        return y


class Flyover:
    """Pure-numpy flyover: feed it the aircraft's position, pull audio out."""

    def __init__(self, range_nm=4.0, volume=0.8, seed=7):
        self.range_nm = max(0.5, range_nm)
        self.volume = max(0.0, min(1.0, volume))
        self.listener = Listener()
        self.synth = Synth(seed)
        self.kind = None
        self.actype = ""
        self.fade = 0.0          # crossfade on aircraft switches

    def set_aircraft(self, kind, actype):
        if (kind, actype) != (self.kind, self.actype):
            self.kind, self.actype = kind, actype
            self.listener.reset()
            self.fade = 0.0

    def add_position(self, t, pos_m):
        before = len(self.listener.hist)
        self.listener.add(t, pos_m)
        if before and len(self.listener.hist) == 1:
            self.fade = 0.0      # jumped to another aircraft

    def render(self, now, n):
        h = self.listener.heard(now) if self.kind else None
        if h is None:
            g_lo = g_hi = 0.0
            dop, cut = 1.0, 2000.0
        else:
            d, dop, aft, elev = h
            base = level_db(d, self.kind, aft, self.range_nm)
            g_lo = self.volume * 10 ** ((base + low_sky_db(elev, self.kind, "low")) / 20)
            g_hi = self.volume * 10 ** ((base + low_sky_db(elev, self.kind, "high")) / 20)
            cut = cutoff_hz(d)
        self.fade = min(1.0, self.fade + n / RATE / 1.5)
        y = self.synth.render(n, self.kind, self.actype, g_lo * self.fade, g_hi * self.fade, dop, cut)
        return np.clip(y, -1, 1)


class FlyoverSound:
    """pygame playback: keeps a channel's queue topped up with fresh chunks."""

    def __init__(self, range_nm=4.0, volume=0.8, enabled=True):
        self.fly = Flyover(range_nm, volume)
        self.ch = None
        self.chans = 2
        if not enabled:
            return
        try:
            import pygame
            if not pygame.mixer.get_init():
                pygame.mixer.init(RATE, -16, 2, 2048)
            rate, _, self.chans = pygame.mixer.get_init()
            if rate != RATE:
                print(f"audio: mixer runs at {rate} Hz, synth assumes {RATE}; pitch will be off")
            self.pg = pygame
            self.ch = pygame.mixer.Channel(0)
            self.t_audio = None
        except Exception as e:
            print(f"audio: off ({e})")
            self.ch = None

    def _chunk(self, now):
        n = int(RATE * CHUNK_SEC)
        y = self.fly.render(now, n)
        pcm = (y * 32767).astype(np.int16)
        pcm = np.ascontiguousarray(np.repeat(pcm[:, None], self.chans, axis=1)) if self.chans > 1 else pcm
        return self.pg.sndarray.make_sound(pcm)

    def update(self, kind, actype, pos_m, now):
        """kind: jet/heavy/heli/prop or None; pos_m: (x, y, z) metres from the shop."""
        if self.ch is None:
            return
        self.fly.set_aircraft(kind, actype)
        if pos_m is not None:
            self.fly.add_position(now, pos_m)
        # Audio clock: chunks are rendered for the moment they'll be heard.
        if not self.ch.get_busy():
            self.t_audio = now
            self.ch.play(self._chunk(self.t_audio))
        while self.ch.get_queue() is None:
            self.t_audio = max(self.t_audio + CHUNK_SEC, now)
            self.ch.queue(self._chunk(self.t_audio))

    def close(self):
        if self.ch is not None:
            self.ch.stop()
