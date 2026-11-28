"""Chooses which aircraft AIR METAL rides.

The point is the pass over the Metal Shop (user, 2026-11-28: rides were
lingering on planes long after they'd gone by, and a jet could cross the
3 NM ring and fly right over the shop while the ride stayed on something
farther out). Rules, first match wins:

1. RING: an aircraft inside RING_NM (JOAN JET's 3 NM ring) and not yet
   past its closest point takes over at once -- unless the current ride is
   itself inside the ring and not yet past its closest point (no ping-pong
   between two close ones). Nearest first.
2. PAST: once the current ride is PAST_SEC beyond its closest point and
   moving away (and has been ridden MIN_HOLD_SEC), switch to the best
   aircraft heading in: ones whose straight-line track crosses the ring
   first, then nearest. Helicopters count HELI_BONUS_NM closer.
3. Nothing heading in: stay until the ride leaves RANGE_NM moving away, its
   signal is gone, or MAX_RIDE_SEC is up -- then the best of whatever's there.

A ride picked from the remote isn't interrupted for MANUAL_HOLD_SEC.
Aircraft above MAX_PICK_ALT_FT never trigger RING and rank last; spotty
reception ranks lower.

Remote Left/Right cycle the NEARBY_COUNT nearest aircraft -- the same list
as JOAN JET's NEARBY line (the nearest, then the four after it).
"""
import math

from geo import KT, M_PER_NM

RANGE_NM = 9.0
RING_NM = 3.0  # JOAN JET's inner ring
NEARBY_COUNT = 5
MAX_PICK_ALT_FT = 25000  # higher than this, there's little to see but haze
HELICOPTER = {"A7"}
SMALL = {"A1", "B1", "B4", "B6"}  # light (< 15,500 lb), glider, ultralight, drone
LOW_ALT_FT = 3000  # below this (MSL), any aircraft counts as low
HELI_BONUS_NM = 2.0
PAST_SEC = 5.0  # this far past the closest point = moving away
MIN_HOLD_SEC = 20.0
MANUAL_HOLD_SEC = 90.0
MAX_RIDE_SEC = 300.0
SLOW_KT = 30.0  # hovering/slow: neither inbound nor outbound
STALE_NM_PER_SEC = 1.0
FRESH_SEC = 3.0  # position reports younger than this cost nothing


def approach(state):
    """-> (cpa_nm, t_cpa_sec, dist_nm) for a flight.state_at() tuple: where
    its ground track, held straight, passes nearest the shop, and when."""
    x, z, _, vx, vz = state[:5]
    dist = math.hypot(x, z)
    v2 = vx * vx + vz * vz
    if v2 < (SLOW_KT * KT) ** 2:
        return dist / M_PER_NM, 0.0, dist / M_PER_NM
    t = -(x * vx + z * vz) / v2
    cx, cz = x + vx * max(t, 0.0), z + vz * max(t, 0.0)
    return math.hypot(cx, cz) / M_PER_NM, t, dist / M_PER_NM


def tier(info):
    if info.category in HELICOPTER:
        return 0
    if info.category in SMALL or (info.alt_baro_ft is not None and info.alt_baro_ft < LOW_ALT_FT):
        return 1
    return 2


class Director:
    def __init__(self):
        self.riding = None
        self.ride_start = 0.0
        self.manual = False  # picked from the remote

    def candidates(self, traffic, now, t_view):
        """{hex: (dist_nm, cpa_nm, t_cpa_sec, rank, high)} for every aircraft in range."""
        out = {}
        for tr in traffic.rideable(now):
            st = tr.state_at(t_view)
            if st is None:
                continue
            cpa_nm, t_cpa, dist_nm = approach(st)
            if dist_nm > RANGE_NM:
                continue
            rank = dist_nm - (HELI_BONUS_NM if tr.info.category in HELICOPTER else 0.0)
            rank += max(tr.max_gap(now) - FRESH_SEC, 0.0) * STALE_NM_PER_SEC
            high = (tr.info.alt_baro_ft or 0) > MAX_PICK_ALT_FT
            out[tr.hex] = (dist_nm, cpa_nm, t_cpa, rank, high)
        return out

    @staticmethod
    def best_inbound(cands, exclude):
        """Heading in (not past closest). Best first: not up in the haze, will
        cross the ring, won't pass its closest point within MIN_HOLD_SEC (a
        far-off pass that's nearly over makes a few-second ride), then rank."""
        inbound = [(c[4], c[1] > RING_NM, c[2] < MIN_HOLD_SEC, c[3], h) for h, c in cands.items()
                   if h != exclude and c[2] >= -PAST_SEC]
        return min(inbound)[-1] if inbound else None

    @staticmethod
    def best_any(cands, exclude):
        rest = [(c[4], c[3], h) for h, c in cands.items() if h != exclude]
        return min(rest)[-1] if rest else None

    def update(self, traffic, now, t_view):
        """Decides whether to keep riding or switch. -> the hex to ride, or None."""
        cands = self.candidates(traffic, now, t_view)
        tr = traffic.tracks.get(self.riding) if self.riding else None
        st = tr.state_at(t_view) if tr else None
        if st is None:  # signal gone, or riding nothing
            self._ride(self.best_inbound(cands, None) or self.best_any(cands, None), now)
            return self.riding
        held = now - self.ride_start
        if self.manual and held < MANUAL_HOLD_SEC:
            return self.riding
        _, t_cpa, dist_nm = approach(st)
        past = t_cpa < -PAST_SEC
        # 1. RING
        if not (dist_nm <= RING_NM and not past):
            ring = sorted((c[0], h) for h, c in cands.items()
                          if h != self.riding and c[0] <= RING_NM and c[2] >= -PAST_SEC and not c[4])
            if ring:
                self._ride(ring[0][1], now)
                return self.riding
        # 2. PAST
        if past and held >= MIN_HOLD_SEC:
            nxt = self.best_inbound(cands, self.riding)
            if nxt and not cands[nxt][4]:  # staying beats a speck in the haze
                self._ride(nxt, now)
                return self.riding
        # 3. out of range moving away, or ridden long enough
        if (dist_nm > RANGE_NM and past) or held > MAX_RIDE_SEC:
            nxt = self.best_inbound(cands, self.riding) or self.best_any(cands, self.riding)
            if nxt or dist_nm > RANGE_NM:
                self._ride(nxt, now)
        return self.riding

    def nearby(self, traffic, now, t_view):
        """The NEARBY_COUNT nearest airborne aircraft, nearest first."""
        out = []
        for tr in traffic.rideable(now):
            st = tr.state_at(t_view)
            if st is not None:
                out.append((math.hypot(st[0], st[1]), tr.hex))
        return [h for _, h in sorted(out)[:NEARBY_COUNT]]

    def step(self, traffic, now, t_view, direction):
        """Remote Left/Right: the next/previous of the nearest aircraft."""
        hexes = self.nearby(traffic, now, t_view)
        if not hexes:
            return self.riding
        if self.riding in hexes:
            i = hexes.index(self.riding) + direction
        else:
            i = 0 if direction > 0 else -1
        self._ride(hexes[i % len(hexes)], now)
        self.manual = True
        return self.riding

    def _ride(self, hex_, now):
        self.riding = hex_
        self.ride_start = now
        self.manual = False
