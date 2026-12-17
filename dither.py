"""The windshield's last step: every pixel snapped to one fixed palette
through a 4x4 Bayer ordered dither, so the textured ground, the sharp
roads and buildings, and the sky gradient all come out of the same
"engine" -- one pixel grid, one palette, one pattern -- instead of a soft
photo with hard lines on top and a banded sky (RGB565 has only 32 levels
of red and blue; a slow gradient bands).

The palette is a fixed 6x7x6 color cube (252 colors, VGA-style: no bias
toward any scene or time of day) plus 4 sky blues from the day sky's own
gradient, without which the pale sky dithers between lavender cube
entries. Picked on the wall 2026-10-29 from side-by-sides against
256x96, an adaptive 256-color palette and EGA-16: "looks much better up
close on the CRT and smooths out nicely when I sit farther away".

Ordered, not error diffusion: the pattern is fixed to the screen, so it
doesn't crawl from frame to frame (same reason as TV DINNER's PIXEL
mode). Nearest color is one lookup in a table indexed by the dithered
color quantized to RGB565, built once at startup (~0.5 s).

METHODS (settings.ini [view] dither), added 2026-12-17 after EXITROW moved
to lower-resolution JVC tubes, where the 4x4 Bayer grid in the sky beat
against the tube's dot pitch as moire:
  bayer      the 4x4 ordered dither above ("on" means this)
  bluenoise  ordered, but thresholds from a 64x64 void-and-cluster tile
             (bluenoise64.npy, tools/make_bluenoise.py): no regular period
             to beat against, still fixed to the screen, same cost
  diffusion  Floyd-Steinberg error diffusion (diffuse.c, compiled once per
             machine into ~/.cache/airmetal): no pattern at all, but any
             change in the picture reshuffles the dots, so it can shimmer
             in motion. Falls back to bluenoise if there's no C compiler.
"""
import ctypes
import hashlib
import os
import subprocess

import numpy as np
import pygame

BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) / 16 - 0.5
AMPLITUDE = 20.0  # dither strength, in 0..255 color units
CUBE_LEVELS = (6, 7, 6)  # R, G, B -- green gets the extra level, as the eye wants
SKY_ELEVATIONS = (1.0, 3.0, 6.0, 10.0)  # degrees: the sky the windshield actually shows
# Nearest-color distance weights (R, G, B) -- roughly how strongly the eye
# notices each channel's difference (TV DINNER's).
COLOR_WEIGHTS = np.array([2.0, 4.0, 3.0], np.float32)
METHODS = ("bayer", "bluenoise", "diffusion")
DIFFUSION_STRENGTH = 0.9  # share of the error passed on; a little under 1 calms the shimmer
_HERE = os.path.dirname(os.path.abspath(__file__))
BLUENOISE_PATH = os.path.join(_HERE, "bluenoise64.npy")
DIFFUSE_SRC = os.path.join(_HERE, "diffuse.c")


def method_name(value):
    """A settings.ini dither value -> a METHODS name, or None for off."""
    v = str(value).strip().lower()
    if v in ("off", "no", "false", "0", "none", ""):
        return None
    if v in ("on", "yes", "true", "1"):
        return "bayer"
    return v if v in METHODS else "bayer"


def _load_diffuse():
    """diffuse.c as a ctypes function, compiling it the first time; None
    if that can't be done here (no compiler, e.g. on the Windows box)."""
    try:
        with open(DIFFUSE_SRC, "rb") as f:
            tag = hashlib.sha1(f.read()).hexdigest()[:10]
        cache = os.path.join(os.path.expanduser("~"), ".cache", "airmetal")
        lib = os.path.join(cache, f"diffuse-{tag}.so")
        if not os.path.exists(lib):
            os.makedirs(cache, exist_ok=True)
            tmp = f"{lib}.{os.getpid()}"
            subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-o", tmp, DIFFUSE_SRC], check=True,
                           capture_output=True, timeout=60)
            os.replace(tmp, lib)
        fn = ctypes.CDLL(lib).fs_dither
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"dither: no error diffusion here ({exc}), using bluenoise")
        return None
    fn.restype = None
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p]
    return fn


def palette(sky_colors):
    """The cube plus the given sky colors, (n, 3) float."""
    lv = [np.linspace(0, 255, n) for n in CUBE_LEVELS]
    cube = np.array(np.meshgrid(*lv, indexing="ij"), np.float32).reshape(3, -1).T
    return np.concatenate([cube, np.asarray(sky_colors, np.float32).reshape(-1, 3)])


class Dither:
    def __init__(self, surface, sky_colors, method="bayer"):
        """`surface`: the windshield (32-bit), dithered in place each frame."""
        self.surface = surface
        self.method = method if method in METHODS else "bayer"
        w, h = surface.get_size()
        pal = palette(sky_colors)
        # Every RGB565 color (bit-expanded back to 8 bits/channel) -> its
        # nearest palette color, as the surface's own mapped pixel value.
        idx = np.arange(65536, dtype=np.uint32)
        c = np.stack([((idx >> 11) & 31) * (255 / 31), ((idx >> 5) & 63) * (255 / 63), (idx & 31) * (255 / 31)],
                     -1).astype(np.float32)
        best = np.zeros(65536, np.intp)
        best_d = np.full(65536, np.inf, np.float32)
        for k, p in enumerate(pal):
            d = (np.square(c - p) * COLOR_WEIGHTS).sum(1)
            closer = d < best_d
            best[closer], best_d[closer] = k, d[closer]
        mapped = np.array([surface.map_rgb(tuple(int(v) for v in p)) for p in pal], np.uint32)
        self.lut = mapped[best]
        if self.method == "diffusion":
            self.fs = _load_diffuse()
            if self.fs is None:
                self.method = "bluenoise"
            else:
                self.mapped = mapped
                self.index_lut = best.astype(np.uint16)
                self.pal = np.ascontiguousarray(pal, np.float32)
                self.out = np.zeros((h, w), np.uint16)
                self.buf = np.zeros(2 * (w + 2) * 3, np.float32)
                return
        # The threshold pattern, (w, h, 1) like surfarray's arrays (x first).
        if self.method == "bluenoise":
            rank = np.load(BLUENOISE_PATH).astype(np.float32)
            tile = (rank + 0.5) / rank.size - 0.5
        else:
            tile = BAYER4.T
        n = tile.shape[0]
        self.offset = (np.tile(tile, (w // n + 1, h // n + 1))[:w, :h, None] * AMPLITUDE).astype(np.float32)

    def apply(self):
        if self.method == "diffusion":
            self._diffuse()
            return
        rgb = pygame.surfarray.array3d(self.surface).astype(np.float32)
        rgb += self.offset
        np.clip(rgb, 0, 255, out=rgb)
        q = rgb.astype(np.uint16)
        index = (q[..., 0] >> 3) << 11
        index |= (q[..., 1] >> 2) << 5
        index |= q[..., 2] >> 3
        pixels = pygame.surfarray.pixels2d(self.surface)
        pixels[...] = self.lut[index]
        del pixels  # unlocks the surface

    def _diffuse(self):
        rgb = np.ascontiguousarray(pygame.surfarray.array3d(self.surface).transpose(1, 0, 2))
        h, w = self.out.shape
        self.fs(rgb.ctypes.data, w, h, self.index_lut.ctypes.data, self.pal.ctypes.data,
                DIFFUSION_STRENGTH, self.out.ctypes.data, self.buf.ctypes.data)
        pixels = pygame.surfarray.pixels2d(self.surface)
        pixels[...] = self.mapped[self.out.T]
        del pixels
