"""Builds bluenoise64.npy, the threshold map for dither.py's "bluenoise" mode:
a 64x64 tile whose 4096 pixels hold ranks with no regular period (Ulichney's
void-and-cluster), so the dither has no grid to beat against a tube's dot
pitch the way the 4x4 Bayer does. Stored as uint16 ranks 0..4095.

Usage: python tools/make_bluenoise.py   (a few seconds; seeded, repeatable)
"""
import os
import sys

import numpy as np

N = 64
SIGMA = 1.5
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bluenoise64.npy")

# A toroidal Gaussian, applied by FFT, so the tile repeats seamlessly.
d = np.minimum(np.arange(N), N - np.arange(N))
g = np.exp(-(d[:, None] ** 2 + d[None, :] ** 2) / (2 * SIGMA ** 2))
G = np.fft.fft2(g)


def energy(bits):
    return np.real(np.fft.ifft2(np.fft.fft2(bits) * G))


def tightest(bits):  # the 1 in the densest cluster
    e = np.where(bits == 1, energy(bits), -np.inf)
    return np.unravel_index(np.argmax(e), bits.shape)


def largest_void(bits):  # the 0 in the emptiest void
    e = np.where(bits == 0, energy(bits), np.inf)
    return np.unravel_index(np.argmin(e), bits.shape)


def main():
    rng = np.random.default_rng(1993)
    total = N * N
    ones = total // 10
    proto = np.zeros((N, N))
    proto.flat[rng.choice(total, ones, replace=False)] = 1
    while True:  # spread the initial points evenly
        a = tightest(proto)
        proto[a] = 0
        b = largest_void(proto)
        if a == b:
            proto[a] = 1
            break
        proto[b] = 1
    rank = np.zeros((N, N), np.int32)
    bits = proto.copy()
    for r in range(ones - 1, -1, -1):  # phase 1: remove clusters, ranks down
        a = tightest(bits)
        bits[a] = 0
        rank[a] = r
    bits = proto.copy()
    for r in range(ones, total // 2):  # phase 2: fill voids up to half
        b = largest_void(bits)
        bits[b] = 1
        rank[b] = r
    for r in range(total // 2, total):  # phase 3: densest clusters of the 0s
        inv = 1 - bits
        a = tightest(inv)
        bits[a] = 1
        rank[a] = r
    assert sorted(rank.flat) == list(range(total))
    np.save(OUT, rank.astype(np.uint16))
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
