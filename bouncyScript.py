#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bounce_sheet.py  -  "Satisfying physics" bouncing-sheet video renderer
=======================================================================
One file. Needs:  numpy, opencv-python-headless, ffmpeg (on PATH).  Pillow is optional (nicer text).

    pip install numpy opencv-python-headless pillow

QUICK START
    python bounce_sheet.py                               # your classic look, now with a sound per ball
    python bounce_sheet.py --list                        # every theme, sound, colour, style, shape...
    python bounce_sheet.py --theme galaxy --duration 30
    python bounce_sheet.py --sound-demo sounds.wav       # hear all materials
    python bounce_sheet.py --preview                     # fast draft before the full render
    python bounce_sheet.py --help                        # every single setting

MAKE IT YOURS
    --duration 45   |  1m30s  |  1:30
    --ball-colors "#ff0055,#ffcc00,#00e5ff"   --color-by angle   --hue-speed 40
    --ball-style marble   --ball-shape star   --ball-size 1.2   --ball-image logo.png
    --bg-top "#001133" --bg-bottom black      --bg-style stars  --bg-image photo.jpg
    --base-design wood --base-color "#b07a45" --base hexagon    --no-base
    --sounds glass,wood --sound-mode mix      --sample mypop.wav  --scale hirajoshi

SETTINGS FILE (keep a look you like)
    python bounce_sheet.py --theme candy --save-config mylook.json
    python bounce_sheet.py --config mylook.json
  A config may also define your own sounds:
    "materials": {"myding": {"f": 2.0, "parts": [[1, 1, 0.3], [2.7, 0.4, 0.1]]}},  "sounds": "myding,wood"
    ratio/volume/decay-seconds per part; optional "noise": [vol, decay, "low"|"high"|"white"],
    "bend": [amount, seconds], "wobble": [depth, Hz], "like": "<existing material to start from>"

THE PHYSICS (default --physics bounce)  - closed-form math, no randomness
    Every dot is a ballistic bouncer y = r + H*p(psi), all dropped from the same height.  The centre's
    clock runs ahead of the rim:  psi = 1/2 + t/T + lead(t) * w(rho, Ra(t))
    lead grows from 0 (flat plate) to its maximum, and the pulled radius Ra grows with time.
    rho = distance from the centre of mass / farthest dot, so it behaves the same for every shape.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import wave

import cv2
import numpy as np

# =============================================================================
# 1.  CANONICAL PHYSICS - the same for every shape / size / base
# =============================================================================
H = 1.0                      # lattice spacing = unit of length
R_VIS = 0.38                 # visual (and floor-contact) radius of a dot
BOUNCE_HEIGHT = 26.0         # apex of centre of mass above its resting height
FALL_TIME = 0.75             # time to fall that height  -> bounce period ~1.5 s
G = 2.0 * BOUNCE_HEIGHT / FALL_TIME ** 2
SUB_HZ = 2880                # physics sub-steps per second (fixed, independent of fps)

# radial-gravity bounce model (default physics) ------------------------------------
LEAD_MAX = 0.45                   # centre's lead over the rim at the END of the video, in bounce cycles
RA0, RA1 = 0.45, 1.65             # radius of the pulled region (1.0 = farthest dot): grows 0 -> end


def smooth01(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


# cloth model (optional, --physics cloth) -- material schedule: (rigid value, loosest value), interpolated geometrically with s(t)
K_STRETCH = (26000.0, 14000.0)
K_SHEAR = (9000.0, 90.0)
K_BEND = (6.0e5, 4.0e4)   # curvature stiffness (plate-like -> floppy)
C_STRETCH = (14.0, 6.0)      # viscous damping along springs
C_SHEAR = (60.0, 5.0)
BEND_BETA = 8e-4             # bend damping = BEND_BETA * k_bend (Rayleigh style, keeps low modes ringing)
LOOSEN_START = 0.10          # fractions of the video duration
LOOSEN_END = 0.72
FLEX_SEED = 6.0              # initial "breathing-mode" velocity (units/s) - seeds the ripples
GROUND_FRICTION = 0.06       # per-substep tangential velocity loss while touching
CENTER_K, CENTER_C = 140.0, 17.0   # weak PD keeping the COM over the base centre
GLOBAL_DAMP = 1.0            # drag on internal motion (relative to COM), 1/s
TILT_K, TILT_C = 64.0, 14.0   # gentle tilt-levelling field (keeps every shape landing flat)
PUMP_K, PUMP_MAX = 400.0, 900.0  # COM energy servo (keeps the apex constant)


def lerp_geo(a, b, s):
    return a * (b / a) ** s


def smootherstep(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (u * (u * 6 - 15) + 10)


# =============================================================================
# 2.  SHAPE LIBRARY  (each returns a list of contours; even-odd rule => holes OK)
# =============================================================================
def _ell(a, b, n=240, t0=0.0, t1=2 * math.pi):
    t = np.linspace(t0, t1, n, endpoint=False)
    return np.c_[a * np.cos(t), b * np.sin(t)]


def _fit_box(c, w, h):
    """scale contour list so its bounding box is exactly w x h"""
    allp = np.vstack(c)
    mn, mx = allp.min(0), allp.max(0)
    sc = np.array([w, h]) / np.maximum(mx - mn, 1e-9)
    return [(p - (mn + mx) / 2) * sc for p in c]


def sh_rect(w, h):
    return [np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])]


def sh_ellipse(w, h):
    return [_ell(w / 2, h / 2)]


def sh_circle(w, h):
    r = (w + h) / 4
    return [_ell(r, r)]


def sh_triangle(w, h):
    return [np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [0, h / 2]])]


def sh_rtriangle(w, h):
    return [np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [-w / 2, h / 2]])]


def sh_diamond(w, h):
    return [np.array([[0, -h / 2], [w / 2, 0], [0, h / 2], [-w / 2, 0]])]


def _reg(n, w, h, rot):
    a = np.radians(rot + 360.0 * np.arange(n) / n)
    return _fit_box([np.c_[np.cos(a), np.sin(a)]], w, h)


def _star(n, w, h, inner, rot=90):
    a = np.radians(rot + 180.0 * np.arange(2 * n) / n)
    r = np.where(np.arange(2 * n) % 2 == 0, 1.0, inner)
    return _fit_box([np.c_[r * np.cos(a), r * np.sin(a)]], w, h)


def sh_heart(w, h):
    t = np.linspace(0, 2 * math.pi, 300, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    return _fit_box([np.c_[x, y]], w, h)


def sh_crescent(w, h):
    d, r2 = 0.46, 0.74
    x = (1 - r2 ** 2 + d ** 2) / (2 * d)
    y = math.sqrt(max(1 - x * x, 1e-9))
    th0 = math.atan2(y, x)
    ou = np.linspace(th0, 2 * math.pi - th0, 160)
    outer = np.c_[np.cos(ou), np.sin(ou)]
    pu = math.atan2(y, x - d)
    ph = np.linspace(2 * math.pi - pu, pu, 130)
    inner = np.c_[d + r2 * np.cos(ph), r2 * np.sin(ph)]
    return _fit_box([np.vstack([outer, inner])], w, h)


def sh_cross(w, h, t=0.36):
    a, b = w / 2, h / 2
    tw, th = w * t / 2, h * t / 2
    pts = [(-tw, -b), (tw, -b), (tw, -th), (a, -th), (a, th), (tw, th),
           (tw, b), (-tw, b), (-tw, th), (-a, th), (-a, -th), (-tw, -th)]
    return [np.array(pts, float)]


def sh_ring(w, h):
    return [_ell(w / 2, h / 2), _ell(w * 0.27, h * 0.27)]


def sh_semicircle(w, h):
    t = np.linspace(0, math.pi, 160)
    return _fit_box([np.c_[np.cos(t), np.sin(t)]], w, h)


def sh_lshape(w, h):
    a = 0.46
    p = np.array([(0, 0), (1, 0), (1, a), (a, a), (a, 1), (0, 1)], float)
    return _fit_box([p], w, h)


def sh_tshape(w, h):
    a, b = 0.42, 0.30
    p = np.array([(0, 1), (1, 1), (1, 1 - a), ((1 + b) / 2, 1 - a), ((1 + b) / 2, 0),
                  ((1 - b) / 2, 0), ((1 - b) / 2, 1 - a), (0, 1 - a)], float)
    return _fit_box([p], w, h)


def sh_arrow(w, h):
    p = np.array([(0, 0.3), (0.55, 0.3), (0.55, 0), (1, 0.5), (0.55, 1), (0.55, 0.7), (0, 0.7)], float)
    return _fit_box([p], w, h)


def sh_gear(w, h):
    t = np.linspace(0, 2 * math.pi, 480, endpoint=False)
    r = 0.80 + 0.20 * np.tanh(3 * np.sin(10 * t)) / math.tanh(3)
    return [np.c_[r * np.cos(t) * w / 2, r * np.sin(t) * h / 2], _ell(w * 0.14, h * 0.14)]


def sh_flower(w, h):
    t = np.linspace(0, 2 * math.pi, 480, endpoint=False)
    r = 0.52 + 0.48 * np.abs(np.cos(3 * t))
    return [np.c_[r * np.cos(t) * w / 2, r * np.sin(t) * h / 2]]


def sh_blob(w, h):
    t = np.linspace(0, 2 * math.pi, 400, endpoint=False)
    r = 1 + 0.16 * np.cos(3 * t + 0.6) + 0.11 * np.cos(5 * t + 1.3) + 0.07 * np.cos(2 * t)
    return _fit_box([np.c_[r * np.cos(t), r * np.sin(t)]], w, h)


def sh_pacman(w, h):
    t = np.linspace(math.radians(38), math.radians(322), 220)
    p = np.vstack([[0, 0], np.c_[np.cos(t), np.sin(t)]])
    return _fit_box([p], w, h)


def sh_teardrop(w, h):
    t = np.linspace(0, 2 * math.pi, 300, endpoint=False)
    x = np.sin(t) * np.sin(t / 2) ** 1.2
    y = np.cos(t)
    return _fit_box([np.c_[x, y]], w, h)


def sh_lens(w, h):
    r = 1.25
    d = math.sqrt(r * r - 1)
    a = math.asin(1 / r)
    t = np.linspace(-a, a, 120)
    right = np.c_[r * np.cos(t) - d, r * np.sin(t)]
    left = np.c_[-(r * np.cos(t) - d), r * np.sin(t)][::-1]
    return _fit_box([np.vstack([right, left])], w, h)


def sh_squircle(w, h):
    t = np.linspace(0, 2 * math.pi, 400, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    x = np.sign(c) * np.abs(c) ** 0.5
    y = np.sign(s) * np.abs(s) ** 0.5
    return [np.c_[x * w / 2, y * h / 2]]


def sh_capsule(w, h):
    r = min(w, h) / 2
    n = 90
    ta = np.linspace(-math.pi / 2, math.pi / 2, n)
    tb = np.linspace(math.pi / 2, 3 * math.pi / 2, n)
    if w >= h:
        a = np.c_[w / 2 - r + r * np.cos(ta), r * np.sin(ta)]
        b = np.c_[-w / 2 + r + r * np.cos(tb), r * np.sin(tb)]
    else:
        a = np.c_[r * np.cos(np.linspace(0, math.pi, n)), h / 2 - r + r * np.sin(np.linspace(0, math.pi, n))]
        b = np.c_[r * np.cos(np.linspace(math.pi, 2 * math.pi, n)), -h / 2 + r + r * np.sin(np.linspace(math.pi, 2 * math.pi, n))]
    return [np.vstack([a, b])]


def sh_trapezoid(w, h):
    return [np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w * 0.28, h / 2], [-w * 0.28, h / 2]])]


def sh_parallelogram(w, h):
    s = w * 0.22
    return [np.array([[-w / 2, -h / 2], [w / 2 - s, -h / 2], [w / 2, h / 2], [-w / 2 + s, h / 2]])]


def sh_chevron(w, h):
    p = np.array([(0, 0), (0.62, 0), (1, 0.5), (0.62, 1), (0, 1), (0.38, 0.5)], float)
    return _fit_box([p], w, h)


SHAPES = {
    "square": sh_rect, "rectangle": sh_rect, "circle": sh_circle, "oval": sh_ellipse,
    "ellipse": sh_ellipse, "triangle": sh_triangle, "right-triangle": sh_rtriangle,
    "diamond": sh_diamond,
    "pentagon": lambda w, h: _reg(5, w, h, 90), "hexagon": lambda w, h: _reg(6, w, h, 0),
    "octagon": lambda w, h: _reg(8, w, h, 22.5),
    "star": lambda w, h: _star(5, w, h, 0.46), "star6": lambda w, h: _star(6, w, h, 0.56),
    "sparkle": lambda w, h: _star(4, w, h, 0.30),
    "heart": sh_heart, "crescent": sh_crescent, "cross": sh_cross, "ring": sh_ring,
    "semicircle": sh_semicircle, "l-shape": sh_lshape, "t-shape": sh_tshape, "arrow": sh_arrow,
    "gear": sh_gear, "flower": sh_flower, "blob": sh_blob, "pacman": sh_pacman,
    "teardrop": sh_teardrop, "lens": sh_lens, "squircle": sh_squircle, "capsule": sh_capsule,
    "trapezoid": sh_trapezoid, "parallelogram": sh_parallelogram, "chevron": sh_chevron,
}
POLAR_SHAPES = {"circle", "oval", "ellipse", "ring", "gear", "flower", "pacman", "semicircle", "lens", "teardrop", "blob"}
FOURFOLD = {"square", "rectangle", "squircle", "cross", "sparkle", "diamond", "ring", "circle", "gear", "octagon", "flower", "star6", "custom"}
BASE_SHAPES = ["match", "square", "circle", "hexagon", "octagon", "rounded", "oval", "diamond"]
BASE_DESIGNS = ["grid", "checker", "rings", "radial", "hex", "dots", "stripes", "plain"]
PALETTES = {   # (centre RGB, edge RGB, cool-compression RGB)
    "violet": ((70, 90, 255), (214, 60, 255), (80, 150, 255)),
    "cyan": ((60, 120, 255), (30, 235, 230), (110, 190, 255)),
    "sunset": ((255, 70, 150), (255, 170, 40), (255, 110, 220)),
    "lime": ((20, 200, 150), (190, 250, 40), (60, 240, 200)),
    "rose": ((150, 70, 255), (255, 80, 150), (200, 120, 255)),
    "ice": ((90, 140, 255), (190, 230, 255), (150, 200, 255)),
    "gold": ((255, 120, 40), (255, 215, 70), (255, 170, 110)),
    "ember": ((236, 64, 18), (255, 200, 30), (255, 140, 40)),
}


# =============================================================================
# 3.  GEOMETRY  (exact area / centroid, even-odd inside test, lattice sampling)
# =============================================================================
def inside_evenodd(pts, contours):
    px, py = pts[:, 0], pts[:, 1]
    par = np.zeros(len(pts), bool)
    for c in contours:
        x1, y1 = c[:, 0], c[:, 1]
        x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
        for a, b, cc, d in zip(x1, y1, x2, y2):
            if b == d:
                continue
            m = ((b > py) != (d > py))
            xi = (cc - a) * (py - b) / (d - b) + a
            par ^= (m & (px < xi))
    return par


def area_centroid(contours):
    """exact area + centroid of a multi-contour region (holes = contours nested at odd depth)"""
    A, Cx, Cy = 0.0, 0.0, 0.0
    for i, c in enumerate(contours):
        x, y = c[:, 0], c[:, 1]
        x2, y2 = np.roll(x, -1), np.roll(y, -1)
        cr = x * y2 - x2 * y
        a = 0.5 * cr.sum()
        if abs(a) < 1e-12:
            continue
        cx = ((x + x2) * cr).sum() / (6 * a)
        cy = ((y + y2) * cr).sum() / (6 * a)
        depth = 0
        for j, o in enumerate(contours):
            if j != i and inside_evenodd(c[:1], [o])[0]:
                depth += 1
        sgn = 1.0 if depth % 2 == 0 else -1.0
        A += sgn * abs(a)
        Cx += sgn * abs(a) * cx
        Cy += sgn * abs(a) * cy
    return A, np.array([Cx / A, Cy / A])


class Sheet:
    """lattice particles + springs, built from an arbitrary outline"""

    def __init__(self, contours, n_target, lattice="square"):
        area, cen = area_centroid(contours)
        sc = math.sqrt(n_target * H * H / area)
        cs = [(c - cen) * sc for c in contours]
        allp = np.vstack(cs)
        if lattice in ("polar", "hex", "spiral"):
            rmax = np.abs(allp).max() * 1.45
            if lattice == "polar":
                # concentric rings of dots, spacing ~H everywhere (like the disc in the reference screenshots)
                rmax = np.abs(allp).max() * 1.02
                P_ = [np.zeros((1, 2))]
                for k in range(1, int(rmax / H) + 2):
                    n = max(6, int(round(2 * math.pi * k)))
                    th = (np.arange(n) + 0.5 * (k % 2)) * 2 * math.pi / n
                    P_.append(np.c_[k * H * np.cos(th), k * H * np.sin(th)])
                pts = np.vstack(P_)
            elif lattice == "hex":
                s_ = H * math.sqrt(2 / math.sqrt(3))
                m_ = int(rmax / s_) + 3
                gi, gj = np.meshgrid(np.arange(-m_, m_ + 1), np.arange(-m_, m_ + 1), indexing="ij")
                pts = np.c_[(gi + 0.5 * (gj % 2)).ravel() * s_, gj.ravel() * s_ * math.sqrt(3) / 2]
            else:
                k = np.arange(int(math.pi * (rmax / H) ** 2) + 1) + 0.5
                r_ = H * np.sqrt(k / math.pi)
                th = k * math.pi * (3 - math.sqrt(5))
                pts = np.c_[r_ * np.cos(th), r_ * np.sin(th)]
            pts = pts[inside_evenodd(pts, cs)]
            com = pts.mean(0)
            self.R = pts - com
            self.outline = [c - com for c in cs]
            self.N = len(self.R)
            self.area_scale = sc
            d = self.R[None, :, :] - self.R[:, None, :]
            dist = np.linalg.norm(d, axis=2)
            cand = (dist > 1e-6) & (dist < 1.8 * H)
            rr = np.linalg.norm(self.R, axis=1, keepdims=True)
            rad = np.where(rr > 1e-6, self.R / np.maximum(rr, 1e-9), np.array([[1.0, 0.0]]))
            tan = np.c_[-rad[:, 1], rad[:, 0]]
            def pick(dirs):
                proj = (d * dirs[:, None, :]).sum(2)
                perp = np.abs(d[..., 0] * dirs[:, None, 1] - d[..., 1] * dirs[:, None, 0])
                sc_ = np.where(cand & (proj > 0.35 * H), proj - 0.7 * perp, -1e9)
                idx = sc_.argmax(1)
                return np.where(sc_.max(1) > -1e8, idx, np.arange(self.N))
            self.nR, self.nL, self.nD, self.nU = pick(tan), pick(-tan), pick(rad), pick(-rad)
        else:
            lo, hi = np.floor(allp.min(0) / H) - 2, np.ceil(allp.max(0) / H) + 2
            gi, gj = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
            gi, gj = gi.ravel(), gj.ravel()
            best = None
            for ox, oy in ((0, 0), (.5, .5), (.5, 0), (0, .5)):
                pts = np.c_[(gi + ox) * H, (gj + oy) * H]
                m = inside_evenodd(pts, cs)
                if m.sum() < 8:
                    continue
                com = pts[m].mean(0)
                score = np.hypot(*com) + 0.002 * abs(int(m.sum()) - n_target)
                if best is None or score < best[0]:
                    best = (score, pts[m], gi[m] + ox, gj[m] + oy, com)
            _, pts, ii, jj, com = best
            self.R = pts - com                       # rest positions, COM at exactly (0,0)
            self.outline = [c - com for c in cs]     # outline in the same frame
            self.N = len(self.R)
            self.area_scale = sc
            # integer lattice coordinates for neighbour lookup (normals)
            key = {(int(round(a * 2)), int(round(b * 2))): k for k, (a, b) in enumerate(zip(ii, jj))}
            def nb(di, dj):
                return np.array([key.get((int(round(a * 2)) + 2 * di, int(round(b * 2)) + 2 * dj), k)
                                 for k, (a, b) in enumerate(zip(ii, jj))])
            self.nR, self.nL, self.nD, self.nU = nb(1, 0), nb(-1, 0), nb(0, 1), nb(0, -1)
        # springs
        I, J, T = [], [], []
        for s in range(0, self.N, 512):
            d = np.linalg.norm(self.R[s:s + 512, None, :] - self.R[None, :, :], axis=2)
            ar = np.arange(s, min(s + 512, self.N))[:, None]
            up = np.arange(self.N)[None, :] > ar
            for typ, (a, b) in enumerate(((0.9, 1.1), (1.3, 1.5))):
                m = up & (d > a * H) & (d < b * H)
                r_, c_ = np.nonzero(m)
                I.append(r_ + s); J.append(c_); T.append(np.full(len(r_), typ))
        self.I, self.J, self.T = np.concatenate(I), np.concatenate(J), np.concatenate(T)
        self.L0 = np.linalg.norm(self.R[self.I] - self.R[self.J], axis=1)
        # bending = curvature (Laplacian) forces on lattice-line triples  a - b - c
        ar = np.arange(self.N)
        TA, TB, TC = [], [], []
        for lo_, hi_ in ((self.nL, self.nR), (self.nU, self.nD)):
            ok = (lo_ != ar) & (hi_ != ar)
            TA.append(lo_[ok]); TB.append(ar[ok]); TC.append(hi_[ok])
        self.TA, self.TB, self.TC = np.concatenate(TA), np.concatenate(TB), np.concatenate(TC)
        self.rho = np.hypot(self.R[:, 0], self.R[:, 1]) / math.sqrt(self.N * H * H / math.pi)
        self.rho_max = np.hypot(self.R[:, 0], self.R[:, 1]) / max(np.hypot(self.R[:, 0], self.R[:, 1]).max(), 1e-9)


# =============================================================================
# 4.  PHYSICS
# =============================================================================
def material(s):
    k = np.array([lerp_geo(*K_STRETCH, s), lerp_geo(*K_SHEAR, s)])
    c = np.array([lerp_geo(*C_STRETCH, s), lerp_geo(*C_SHEAR, s)])
    kb = lerp_geo(*K_BEND, s)
    return k, c, kb, BEND_BETA * kb


def simulate(sheet, duration, fps, preroll=0.25, log=print):
    """returns pos[F,N,3] float32, impact list [(t, impulse/N, s)]"""
    N = sheet.N
    dt = 1.0 / SUB_HZ
    sub = int(round(SUB_HZ / fps))
    P = np.zeros((N, 3))
    P[:, 0], P[:, 2] = sheet.R[:, 0], sheet.R[:, 1]
    y_rest = R_VIS
    y_apex = y_rest + BOUNCE_HEIGHT
    P[:, 1] = y_apex
    V = np.zeros((N, 3))
    # seed a breathing mode (zero net momentum) -> bowl <-> dome ripples that grow as the sheet loosens
    prof = sheet.rho ** 2 - np.mean(sheet.rho ** 2)
    V[:, 1] = FLEX_SEED * prof / max(np.abs(prof).max(), 1e-9)
    I, J, T, L0 = sheet.I, sheet.J, sheet.T, sheet.L0
    TA, TB, TC = sheet.TA, sheet.TB, sheet.TC
    Rr = sheet.R
    Rinv = np.linalg.inv(Rr.T @ Rr)
    frames = int(round(duration * fps))
    out = np.zeros((frames, N, 3), np.float32)
    impacts = []                     # per-substep reflected impulse
    imp_t, imp_v, imp_s = [], [], []
    total_steps = int(round((duration + preroll) * SUB_HZ))
    step = 0
    t_wall = time.time()
    frame_i = 0
    s_cache, k_cache = -1, None
    while frame_i < frames:
        for _ in range(sub):
            t = step * dt - preroll
            s = smootherstep((t / duration - LOOSEN_START) / (LOOSEN_END - LOOSEN_START))
            if s != s_cache:
                kk, cc, kb, cb = material(s)
                kE, cE = kk[T], cc[T]
                s_cache = s
            d = P[J] - P[I]
            ln = np.sqrt((d * d).sum(1))
            ln = np.maximum(ln, 1e-9)
            n = d / ln[:, None]
            rel = ((V[J] - V[I]) * n).sum(1)
            f = n * (kE * (ln - L0) + cE * rel)[:, None]
            F = np.empty((N, 3))
            for ax in range(3):
                F[:, ax] = np.bincount(I, f[:, ax], N) - np.bincount(J, f[:, ax], N)
            # bending: resist deviation of b from the midpoint of its lattice neighbours a, c
            dvec = P[TB] - 0.5 * (P[TA] + P[TC]) 
            dvel = V[TB] - 0.5 * (V[TA] + V[TC])
            fb = kb * dvec + cb * dvel
            for ax in range(3):
                F[:, ax] += (np.bincount(TA, 0.5 * fb[:, ax], N) + np.bincount(TC, 0.5 * fb[:, ax], N)
                             - np.bincount(TB, fb[:, ax], N))
            F[:, 1] -= G
            F -= GLOBAL_DAMP * (V - V.mean(0))
            # tilt levelling: fit the mean plane slope of the sheet and push it back to level
            sv = Rinv @ (Rr.T @ P[:, 1])
            sd = Rinv @ (Rr.T @ V[:, 1])
            F[:, 1] -= TILT_K * (Rr @ sv) + TILT_C * (Rr @ sd)
            com_xz = P[:, [0, 2]].mean(0)
            v_xz = V[:, [0, 2]].mean(0)
            F[:, 0] -= CENTER_K * com_xz[0] + CENTER_C * v_xz[0]
            F[:, 2] -= CENTER_K * com_xz[1] + CENTER_C * v_xz[1]
            # energy servo: while the COM rises with less energy than the target apex, a smooth
            # uniform push (the "trampoline") tops it up -> identical apex on every bounce
            vc = V[:, 1].mean()
            if vc > 0:
                deficit = BOUNCE_HEIGHT - (P[:, 1].mean() - y_rest + vc * vc / (2 * G))
                F[:, 1] += max(-PUMP_MAX, min(PUMP_MAX, PUMP_K * deficit))
            V += F * dt
            P += V * dt
            # perfectly elastic floor with a touch of friction
            low = P[:, 1] < y_rest
            if low.any():
                down = low & (V[:, 1] < 0)
                if down.any():
                    imp = float((-2.0 * V[down, 1]).sum())
                    V[down, 1] *= -1.0
                    imp_t.append(t); imp_v.append(imp / N); imp_s.append(s)
                P[low, 1] = y_rest
                V[low, 0] *= (1 - GROUND_FRICTION)
                V[low, 2] *= (1 - GROUND_FRICTION)
            step += 1
        if step * dt >= preroll - 1e-9:
            out[frame_i] = P
            frame_i += 1
        if frame_i % 120 == 0 and frame_i:
            pass
    log(f"  physics: {N} particles, {len(I)} springs, {step} substeps, {time.time() - t_wall:.1f}s")
    return out, (np.array(imp_t), np.array(imp_v), np.array(imp_s))


def radial_fields(sheet, t, duration, ramp, preroll=0.25):
    """the motion itself:  t (K,) -> y, psi, A  (K, N)  and u (K,)"""
    rho = sheet.rho_max[None, :]
    T = 2.0 * FALL_TIME
    t = np.asarray(t, float)[:, None]
    u = np.clip(t / ramp, 0.0, 1.0)                     # 0 at the start -> 1 when fully developed
    lead = LEAD_MAX * u                                 # grows steadily: a little more with EVERY bounce
    Ra = RA0 + (RA1 - RA0) * u
    xx = np.clip(rho / Ra, 0.0, 1.0)
    w = 1.0 - xx * xx * (3 - 2 * xx)                    # smooth falloff: 1 at the centre -> 0 at radius Ra
    psi = 0.5 + (t + preroll) / T + lead * w
    A = np.ones_like(psi)                               # every dot always returns to its full initial height
    f = psi - np.floor(psi)
    y = R_VIS + BOUNCE_HEIGHT * A * (1.0 - (2 * f - 1) ** 2)
    return y, psi, A, u[:, 0]


def simulate_radial(sheet, duration, fps, preroll=0.25, log=print, ramp=None):
    """
    RADIAL-GRAVITY BOUNCE MODEL (the look of the reference reels) - closed-form, 100 % math.

    Every dot follows the same ballistic bounce  y = r + A * H * p(psi),  p = 1-(2*frac(psi)-1)^2
    (a parabola: exactly what constant gravity gives), all dropped from the same height, so the sheet
    starts as a hard flat plate.  Gravity is stronger toward the centre, which makes the centre's
    clock run ahead:   psi = 1/2 + t/T + lead(t) * w(rho, Ra(t))
        * w = smooth falloff, 1 at the centre -> 0 at radius Ra ; Ra grows with time
        * lead(t) grows linearly 0 -> LEAD_MAX over the video -> centre hits the floor earlier and earlier
        * A = 1: EVERY dot returns to exactly its initial height on EVERY bounce (perfect elasticity)
    rho = distance from the centre of mass / farthest dot, so it is identical for every shape.
    """
    N = sheet.N
    ramp = ramp or duration
    T = 2.0 * FALL_TIME

    def fields(t):
        return radial_fields(sheet, t, duration, ramp, preroll)

    t_wall = time.time()
    frames = int(round(duration * fps))
    out = np.zeros((frames, N, 3), np.float32)
    out[:, :, 0] = sheet.R[:, 0]
    out[:, :, 2] = sheet.R[:, 1]
    out[:, :, 1] = fields(np.arange(frames) / fps)[0]
    # impacts (for the sound): every time a dot's phase crosses an integer it hits the floor
    imp_t, imp_v, imp_s = [], [], []
    grid = np.arange(-preroll, duration, 1.0 / 600.0)
    prev = None
    for c0 in range(0, len(grid), 1200):
        tg = grid[max(c0 - 1, 0): c0 + 1200]
        _, psi, A, u = fields(tg)
        n = np.floor(psi)
        hit = n[1:] > n[:-1]
        sp = np.where(hit, 8.0 * BOUNCE_HEIGHT * A[1:] / T, 0.0).sum(1) / N     # 2*|v| per dot, per N
        for k in np.nonzero(sp > 0)[0]:
            imp_t.append(tg[k + 1]); imp_v.append(float(sp[k])); imp_s.append(float(u[k + 1]))
    log(f"  physics(radial): {N} dots, {len(imp_t)} impact slots, {time.time() - t_wall:.1f}s")
    return out, (np.array(imp_t), np.array(imp_v), np.array(imp_s))


# =============================================================================
# 5.  AUDIO
#     - every ball makes its own little sound when it lands
#     - 20 synthesised materials + your own sample files + your own recipes
# =============================================================================
SR = 44100

# name: f = frequency multiplier, parts = [(ratio, amplitude, decay_seconds)], noise = (amp, decay, tone)
#       bend = (amount, seconds): pitch glide, +starts high / -starts low ; wobble = (depth, Hz)
#       attack = seconds ; gain = loudness ; wave = "sine" | "square"
MATERIALS = {
    "rubber":    dict(f=0.50, parts=[(1, 1, .085), (1.5, .25, .05)], noise=(.14, .006, "low"), bend=(.9, .022), gain=1.10),
    "glass":     dict(f=3.00, parts=[(1, 1, .11), (2.32, .5, .065), (4.25, .26, .035), (6.6, .1, .02)], noise=(.35, .0014, "high"), gain=.70),
    "wood":      dict(f=1.20, parts=[(1, 1, .065), (2.57, .42, .028), (4.9, .18, .014)], noise=(.35, .004, "low"), gain=1.05),
    "marimba":   dict(f=1.00, parts=[(1, 1, .32), (3.93, .3, .07), (9.2, .08, .025)], noise=(.08, .003, "low"), gain=.90),
    "xylophone": dict(f=2.00, parts=[(1, 1, .20), (3.0, .45, .065), (6.1, .18, .03)], noise=(.14, .002, "white"), gain=.75),
    "kalimba":   dict(f=1.00, parts=[(1, 1, .42), (2.0, .12, .2), (5.4, .2, .07)], noise=(.10, .002, "white"), gain=.85),
    "bell":      dict(f=2.00, parts=[(.5, .25, .8), (1, 1, .6), (2.0, .35, .42), (2.76, .3, .3), (5.4, .14, .15)], gain=.55),
    "crystal":   dict(f=4.00, parts=[(1, 1, .45), (1.004, .7, .45), (2.41, .25, .22)], attack=.002, gain=.45),
    "chime":     dict(f=2.00, parts=[(1, 1, .75), (2.756, .35, .38), (5.404, .12, .18)], gain=.55),
    "metal":     dict(f=2.20, parts=[(1, 1, .24), (1.51, .6, .19), (2.74, .42, .13), (3.76, .28, .09), (5.1, .18, .055)], noise=(.25, .0015, "high"), gain=.55),
    "ceramic":   dict(f=2.50, parts=[(1, 1, .06), (1.73, .55, .042), (3.1, .3, .024)], noise=(.3, .0016, "white"), gain=.75),
    "plastic":   dict(f=2.00, parts=[(1, 1, .030), (2.13, .42, .018), (3.4, .2, .012)], noise=(.3, .0022, "white"), gain=.85),
    "water":     dict(f=1.50, parts=[(1, 1, .065)], bend=(-.55, .028), attack=.004, gain=.95),
    "bubble":    dict(f=1.00, parts=[(1, 1, .045), (2, .12, .02)], bend=(-.75, .040), attack=.006, gain=1.00),
    "thock":     dict(f=0.55, parts=[(1, 1, .035), (2.4, .35, .018)], noise=(.8, .009, "low"), gain=1.10),
    "drum":      dict(f=0.45, parts=[(1, 1, .14), (1.59, .35, .07)], noise=(.25, .012, "low"), bend=(.55, .035), gain=1.10),
    "boing":     dict(f=0.70, parts=[(1, 1, .22), (2.76, .3, .08)], wobble=(.13, 19.0), bend=(.25, .06), gain=.85),
    "piano":     dict(f=1.00, parts=[(1, 1, .50), (2, .45, .30), (3, .22, .20), (4, .12, .12)], attack=.003, noise=(.06, .004, "low"), gain=.80),
    "felt":      dict(f=0.80, parts=[(1, .7, .08)], noise=(.7, .018, "low"), attack=.004, gain=.90),
    "retro":     dict(f=1.00, parts=[(1, 1, .07)], wave="square", gain=.35),
}
SCALES = {
    "pentatonic": (0, 2, 4, 7, 9), "minor-pentatonic": (0, 3, 5, 7, 10), "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10), "hirajoshi": (0, 2, 3, 7, 8), "dorian": (0, 2, 3, 5, 7, 9, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11), "blues": (0, 3, 5, 6, 7, 10), "arabic": (0, 1, 4, 5, 7, 8, 11),
    "chord": (0, 4, 7, 11), "chromatic": tuple(range(12)), "one-note": (0,),
}
SOUND_MODES = ["cycle", "mix", "ball", "rings", "sectors", "classic"]
PITCH_BY = ["radius", "radius-reverse", "angle", "x", "random", "bounce", "same"]


def note_freq(name):
    """'C4', 'F#3', 'Bb5' or a plain number in Hz"""
    try:
        return float(name)
    except ValueError:
        pass
    n = name.strip().upper()
    base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    try:
        semi, rest = base[n[0]], n[1:]
        if rest.startswith("#"):
            semi, rest = semi + 1, rest[1:]
        elif rest.startswith("B"):
            semi, rest = semi - 1, rest[1:]
        return 440.0 * 2 ** ((semi + 12 * (int(rest) + 1) - 69) / 12)
    except (KeyError, ValueError, IndexError):
        sys.exit(f"bad note '{name}' (examples: C4, F#3, Bb5, or Hz like 261.6)")


def synth(mat, f0, rng, length=1.0):
    """one hit of a material at base pitch f0 (mono float32, peak = gain)"""
    parts = mat.get("parts", [(1, 1, .1)])
    noise = mat.get("noise")
    longest = max([p[2] for p in parts] + ([noise[1]] if noise else [])) * length
    n = int(min(2.5, longest * 6 + 0.01) * SR)
    t = np.arange(n) / SR
    f = f0 * mat.get("f", 1.0) * (1 + rng.uniform(-.004, .004))
    mod = np.ones(n)
    if "bend" in mat:
        amt, tau = mat["bend"]
        mod = mod + amt * np.exp(-t / tau)
    if "wobble" in mat:
        dep, hz = mat["wobble"]
        mod = mod * (1 + dep * np.sin(2 * np.pi * hz * t) * np.exp(-t / 0.18))
    phase = 2 * np.pi * np.cumsum(f * mod) / SR
    y = np.zeros(n)
    for ratio, amp, dec in parts:
        if f * ratio > SR * 0.45:
            continue
        osc = np.sin(phase * ratio)
        if mat.get("wave") == "square":
            osc = np.sign(osc) * 0.6
        y += amp * osc * np.exp(-t / (dec * length))
    if noise:
        amp, dec, tone = noise
        z = rng.randn(n + 16)
        if tone == "low":
            z = np.convolve(z, np.ones(12) / 12, "same") * 2.5
        elif tone == "high":
            z = np.diff(z, prepend=0.0) * 0.7
        y += amp * z[:n] * np.exp(-t / (dec * length))
    att = max(int(mat.get("attack", 0.0006) * SR), 2)
    y[:att] *= np.linspace(0, 1, att)[:len(y[:att])]
    tail = min(n, int(0.008 * SR))
    y[-tail:] *= np.linspace(1, 0, tail)
    return (y / max(np.abs(y).max(), 1e-9) * mat.get("gain", 1.0)).astype(np.float32)


def load_audio(path):
    """any format ffmpeg understands -> mono float32"""
    if not os.path.exists(path):
        sys.exit(f"audio file not found: {path}")
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True).stdout
    y = np.frombuffer(raw, np.float32).copy()
    if not len(y):
        sys.exit(f"could not read audio from {path}")
    return y


def radial_hits(sheet, duration, ramp, preroll=0.25):
    """exact landing time of every ball -> (time, ball index, bounce number)"""
    dt = 1.0 / 240.0
    grid = np.arange(-preroll, duration + dt, dt)
    ts, ids, nums = [], [], []
    for c0 in range(0, len(grid) - 1, 1000):
        tg = grid[c0: c0 + 1001]
        psi = radial_fields(sheet, tg, duration, ramp, preroll)[1]
        n = np.floor(psi)
        k, i = np.nonzero(n[1:] > n[:-1])
        frac = (n[k + 1, i] - psi[k, i]) / np.maximum(psi[k + 1, i] - psi[k, i], 1e-12)
        ts.append(tg[k] + frac * dt); ids.append(i); nums.append(n[k + 1, i])
    t, i, num = np.concatenate(ts), np.concatenate(ids), np.concatenate(nums).astype(int)
    m = (t >= 0) & (t < duration)
    return t[m], i[m], num[m]


def hits_from_positions(pos, fps):
    """for the cloth model: a hit = a ball turning upward close to the floor"""
    y = pos[:, :, 1]
    low = (y[1:-1] <= y[:-2]) & (y[1:-1] < y[2:]) & (y[1:-1] < R_VIS + 1.0)
    f, i = np.nonzero(low)
    order = np.lexsort((f, i))
    f, i = f[order], i[order]
    num = np.ones(len(i), int)
    keep = np.ones(len(i), bool)
    last_f = -10 ** 9
    for k in range(len(i)):
        new_ball = k == 0 or i[k] != i[k - 1]
        if new_ball:
            count, last_f = 0, -10 ** 9
        if f[k] - last_f < fps * 0.25:
            keep[k] = False
            continue
        last_f = f[k]; count += 1; num[k] = count
    return (f[keep] + 1) / fps, i[keep], num[keep]


def reverb(x, amount, seed, size=1.0):
    if amount <= 0:
        return x
    rng = np.random.RandomState(seed)
    m = int(0.45 * size * SR)
    ir = rng.randn(m) * np.exp(-np.arange(m) / (0.11 * size * SR))
    ir /= np.abs(ir).sum() * 0.35 + 1e-9
    L = 1
    while L < len(x) + m:
        L *= 2
    return x + amount * np.fft.irfft(np.fft.rfft(x, L) * np.fft.rfft(ir, L), L)[:len(x)]


def write_wav(path, st):
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(st, -1, 1) * 32767).astype("<i2").tobytes())


def sound_bank_setup(a):
    """materials table (built-ins + config recipes + sample files) and the list to use"""
    mats = {k: dict(v) for k, v in MATERIALS.items()}
    for name, rec in (a.materials or {}).items():
        mats[name] = dict(mats.get(rec.get("like"), {}), **rec)
    sample_names = []
    for path in [p for p in (a.sample or "").split(",") if p]:
        name = os.path.splitext(os.path.basename(path))[0]
        mats[name] = dict(sample=load_audio(path), gain=1.0)
        sample_names.append(name)
    names = [s.strip() for s in a.sounds.split(",") if s.strip()]
    if sample_names and not a.sounds_given:
        names = sample_names
    if names == ["all"]:
        names = list(mats)
    bad = [s for s in names if s not in mats]
    if bad:
        sys.exit(f"unknown sound(s): {', '.join(bad)}. Available: {', '.join(mats)}")
    return mats, names


def make_ball_audio(path, duration, sheet, hits, a, seed=11):
    """one sound per ball landing"""
    t_h, i_h, num_h = hits
    mats, names = sound_bank_setup(a)
    rng = np.random.RandomState(seed)
    n = int(duration * SR)
    R = sheet.R
    N = sheet.N
    scale = SCALES[a.scale]
    steps = np.array([12 * o + s for o in range(max(1, a.octaves)) for s in scale])
    freqs = note_freq(a.note) * 2.0 ** (steps / 12.0)
    K = len(freqs)
    ang = (np.arctan2(R[:, 1], R[:, 0]) / (2 * np.pi)) % 1.0
    xr = (R[:, 0] - R[:, 0].min()) / max(np.ptp(R[:, 0]), 1e-9)
    u = {"radius": sheet.rho_max, "radius-reverse": 1 - sheet.rho_max, "angle": ang, "x": xr,
         "random": rng.rand(N), "same": np.zeros(N), "bounce": None}[a.pitch_by]
    voiced = rng.rand(N) < a.sound_density
    m = voiced[i_h]
    t_h, i_h, num_h = t_h[m], i_h[m], num_h[m]
    st = np.zeros((n + 4 * SR, 2), np.float64)
    if len(t_h):
        note = (num_h - 1) % K if u is None else np.minimum((u[i_h] * K).astype(int), K - 1)
        L = len(names)
        if a.sound_mode == "cycle":
            mi = ((num_h - 1) // max(1, a.sound_every)) % L
        elif a.sound_mode == "mix":
            mi = rng.randint(0, L, len(t_h))
        elif a.sound_mode == "ball":
            mi = rng.randint(0, L, N)[i_h]
        elif a.sound_mode == "rings":
            mi = np.minimum((sheet.rho_max[i_h] * L).astype(int), L - 1)
        else:  # sectors
            mi = np.minimum((ang[i_h] * L).astype(int), L - 1)
        # loudness: many balls landing together share the energy
        bins = (t_h / 0.03).astype(int)
        crowd = np.bincount(bins, minlength=bins.max() + 2)
        crowd = np.convolve(crowd, [0.5, 1.0, 0.5], "same") / 1.5
        amp = 1.0 / np.maximum(crowd[bins], 1.0) ** 0.55 * rng.uniform(.75, 1.0, len(t_h))
        # tiny random offset so balls sound like many balls, not one click
        jit = rng.uniform(0, a.jitter / 1000.0, len(t_h))
        at = np.clip(((t_h + jit) * SR).astype(np.int64), 0, n - 1)
        yaw = math.radians(a.yaw)
        side = R[:, 0] * math.cos(yaw) - R[:, 1] * math.sin(yaw)
        side = side / max(np.abs(side).max(), 1e-9)
        pan = np.round(np.clip(side[i_h] * a.stereo, -1, 1) * 3).astype(int) + 3      # 7 positions
        variant = rng.randint(0, 3, len(t_h))
        # merge hits that would be indistinguishable (same voice within 3 ms)
        slot = at // 132
        key = (((slot * L + mi) * K + note) * 7 + pan) * 3 + variant
        uniq, first, inv = np.unique(key, return_index=True, return_inverse=True)
        power = np.sqrt(np.bincount(inv, amp ** 2))
        cache = {}
        for g, k in enumerate(first):
            ck = (mi[k], note[k], variant[k])
            smp = cache.get(ck)
            if smp is None:
                mat = mats[names[ck[0]]]
                if "sample" in mat:
                    ratio = freqs[ck[1]] / freqs[K // 2] * (1 + .006 * (ck[2] - 1))
                    src = mat["sample"]
                    smp = np.interp(np.arange(0, len(src) - 1, ratio), np.arange(len(src)), src).astype(np.float32)
                    smp *= mat.get("gain", 1.0) / max(np.abs(smp).max(), 1e-9)
                else:
                    smp = synth(mat, freqs[ck[1]], np.random.RandomState(100 + int(ck[1]) * 7 + int(ck[2])), a.ring)
                cache[ck] = smp
            s0 = int(at[k])
            s1 = min(s0 + len(smp), len(st))
            th = (pan[k] / 6.0) * math.pi / 2
            st[s0:s1, 0] += smp[:s1 - s0] * (power[g] * math.cos(th))
            st[s0:s1, 1] += smp[:s1 - s0] * (power[g] * math.sin(th))
        # optional deep "whump" under each wave
        if a.thump > 0:
            cnt = np.bincount((t_h / 0.05).astype(int))
            tt = np.arange(int(0.5 * SR)) / SR
            body = np.sin(2 * np.pi * np.cumsum(52 + 80 * np.exp(-tt / 0.045)) / SR) * np.exp(-tt / 0.13)
            body[:64] *= np.linspace(0, 1, 64)
            peak = cnt.max()
            for b in range(len(cnt)):
                if cnt[b] >= max(cnt[max(b - 2, 0):b + 3].max(), 0.04 * N):
                    s0 = int(b * 0.05 * SR)
                    s1 = min(s0 + len(body), len(st))
                    st[s0:s1] += (body[:s1 - s0] * a.thump * 0.9 * math.sqrt(cnt[b] / peak))[:, None]
    st = st[:n]
    for ch in range(2):
        st[:, ch] = reverb(st[:, ch], a.reverb, 7 + ch, a.reverb_size)
    finish_audio(path, st, duration, a)
    return len(t_h), names


def finish_audio(path, st, duration, a):
    """level, music bed, soft limiter, fades"""
    n = len(st)
    loud = np.percentile(np.abs(st), 99.7) if np.abs(st).max() > 0 else 1.0
    st = st / max(loud, 1e-9) * 0.62 * a.volume
    if a.music:
        mu = load_audio(a.music)
        mu = np.resize(mu, n)
        st = st + (mu * a.music_volume)[:, None]
    st = np.tanh(st * 1.2) * 0.95
    fin = max(int(0.01 * SR), int(a.fade_in * SR))
    fout = max(int(0.08 * SR), int(a.fade_out * SR))
    fin, fout = min(fin, n), min(fout, n)
    st[:fin] *= np.linspace(0, 1, fin)[:, None]
    st[-fout:] *= np.linspace(1, 0, fout)[:, None]
    write_wav(path, st)


def sound_demo(path, a):
    """every material playing a short scale, one after another"""
    mats, _ = sound_bank_setup(a)
    steps = [0, 4, 7, 12, 16]
    f0 = note_freq(a.note)
    buf = np.zeros(int((len(mats) * 1.5 + 2) * SR))
    t = 0.2
    for name, mat in mats.items():
        print(f"  {t:6.1f}s  {name}")
        for k, semi in enumerate(steps):
            if "sample" in mat:
                smp = mat["sample"]
            else:
                smp = synth(mat, f0 * 2 ** (semi / 12), np.random.RandomState(k), a.ring)
            s0 = int((t + k * 0.17) * SR)
            s1 = min(s0 + len(smp), len(buf))
            buf[s0:s1] += smp[:s1 - s0] * 0.5
        t += 1.5
    buf = reverb(buf, a.reverb, 7)
    write_wav(path, np.stack([buf, buf], 1) * 0.9)


def make_audio(path, duration, impacts, sr=44100):
    """--sound-mode classic: the original single thump + boing per wave"""
    t_i, v_i, s_i = impacts
    n = int(duration * sr)
    buf = np.zeros(n + sr * 2)
    events = []
    if len(t_i):
        order = np.argsort(t_i)
        t_i, v_i, s_i = t_i[order], v_i[order], s_i[order]
        start = 0
        for k in range(1, len(t_i) + 1):
            if k == len(t_i) or t_i[k] - t_i[k - 1] > 0.12:
                w = v_i[start:k]
                events.append(((t_i[start:k] * w).sum() / w.sum(), w.sum(), s_i[start:k].mean()))
                start = k
    rng = np.random.RandomState(7)
    for te, strength, s in events:
        if te < 0 or te >= duration:
            continue
        amp = float(np.clip(strength / 139.0, 0.2, 1.0)) ** 0.6
        m = int(1.6 * sr)
        tt = np.arange(m) / sr
        f = 56 + 90 * np.exp(-tt / 0.05)
        body = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-tt / (0.14 + 0.16 * s))
        click = rng.randn(m) * np.exp(-tt / 0.004) * (0.55 - 0.3 * s)
        fb = 340 - 120 * s
        wob = 1 + 0.04 * s * np.sin(2 * np.pi * 5.5 * tt) * np.exp(-tt / 0.5)
        boing = (np.sin(2 * np.pi * np.cumsum(fb * wob * (1 + 0.25 * np.exp(-tt / 0.06))) / sr)
                 + 0.45 * np.sin(2 * np.pi * np.cumsum(fb * 2.76 * wob) / sr) * np.exp(-tt / 0.18)
                 ) * np.exp(-tt / (0.16 + 0.34 * s)) * (0.10 + 0.22 * s)
        hit = (body * 0.95 + click * 0.5 + boing) * amp
        a = int(te * sr)
        buf[a:a + m] += hit[:max(0, min(m, len(buf) - a))]
    buf = buf[:n]
    # cheap reverb: exponentially decaying noise impulse response, 16 % wet
    ir = rng.randn(int(0.45 * sr)) * np.exp(-np.arange(int(0.45 * sr)) / (0.11 * sr))
    ir /= np.abs(ir).sum() * 0.35 + 1e-9
    L = n + len(ir)
    wet = np.fft.irfft(np.fft.rfft(buf, L) * np.fft.rfft(ir, L), L)[:n]
    buf = buf + 0.16 * wet
    buf = np.tanh(buf * 1.4) / np.tanh(1.4) * 0.8
    fade = int(0.02 * sr)
    buf[:fade] *= np.linspace(0, 1, fade)
    buf[-fade * 4:] *= np.linspace(1, 0, fade * 4)
    st = np.stack([buf, np.roll(buf, 12)], 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(st, -1, 1) * 32767).astype("<i2").tobytes())
    return len(events)


# =============================================================================
# 6.  COLOURS, PALETTES, BALL STYLES, THEMES
# =============================================================================
NAMED = {
    "black": "000000", "white": "ffffff", "grey": "808080", "gray": "808080", "red": "ff3040", "green": "30d060",
    "blue": "3070ff", "yellow": "ffe030", "orange": "ff8a20", "purple": "9040ff", "pink": "ff60b0",
    "cyan": "20e8ff", "magenta": "ff30e0", "lime": "b0ff20", "teal": "109c98", "navy": "0a1040",
    "gold": "ffc830", "silver": "c8ccd4", "brown": "8a5a30", "maroon": "701828", "cream": "fff2d8",
    "mint": "90f0c8", "coral": "ff7060", "violet": "8060ff", "indigo": "4030a0", "sky": "70c0ff",
}


def rgb(s):
    """'#ff8800', '#f80', 'orange' or '255,136,0'  ->  float32 RGB"""
    if not isinstance(s, str):
        return np.array(s, np.float32)
    t = s.strip().lower()
    if "," in t:
        v = [float(x) for x in t.split(",")]
        if len(v) == 3:
            return np.array(v, np.float32)
    t = NAMED.get(t, t).lstrip("#")
    if len(t) == 3:
        t = "".join(c * 2 for c in t)
    try:
        if len(t) != 6:
            raise ValueError
        return np.array([int(t[i:i + 2], 16) for i in (0, 2, 4)], np.float32)
    except ValueError:
        sys.exit(f"bad colour '{s}' (use #rrggbb, r,g,b or a name: {', '.join(NAMED)})")


def bgr_t(c):
    return tuple(int(v) for v in np.clip(c, 0, 255)[::-1])


# 3+ colour palettes go centre -> edge
MORE_PALETTES = {
    "rainbow": ["#ff3b30", "#ff9500", "#ffdd00", "#34e05a", "#20c8ff", "#4060ff", "#b040ff"],
    "neon": ["#00f5ff", "#7c4dff", "#ff2bd6"],
    "pastel": ["#ffb3c6", "#ffe5a0", "#b8f2c9", "#aee0ff", "#d4c1ff"],
    "candy": ["#ff4f8b", "#ffd23f", "#3ddcff"],
    "ocean": ["#052c65", "#0a7bc2", "#21d4c2", "#d8fff4"],
    "forest": ["#1e6b3a", "#6fbf3a", "#e8e06a"],
    "fire": ["#fff2a0", "#ffae00", "#ff4a00", "#b80a20"],
    "aurora": ["#33ffb0", "#28b0ff", "#8a4dff", "#ff5fc8"],
    "galaxy": ["#fff4ff", "#c77dff", "#5a3df0", "#1b2a8a"],
    "synthwave": ["#ffe14d", "#ff5e9c", "#a23bff", "#2bd9ff"],
    "mono": ["#ffffff", "#8c95a3"],
    "ink": ["#111318", "#4a5263"],
    "bw": ["#ffffff", "#202020"],
    "peach": ["#ff8f70", "#ffc9a3", "#ff6f91"],
    "mint": ["#0fb78f", "#c8ffe4"],
    "marbles": ["#19a5ff", "#14d27a", "#ffb200", "#ff3d5a", "#9b59ff"],
}
ALL_PALETTES = list(PALETTES) + list(MORE_PALETTES)

# layer = (size, x-offset, y-offset, tone, line-thickness or 0 = filled, min radius in 1/16 px)
STYLES = {
    "glow":    [(1.0, 0, 0, "rim", 0, 0), (.82, .10, .12, "body", 0, 0), (.30, .30, .36, "spec", 0, 8)],
    "flat":    [(1.0, 0, 0, "body", 0, 0)],
    "matte":   [(1.0, 0, 0, "rim", 0, 0), (.88, .05, .07, "body", 0, 0), (.50, .14, .18, "soft", 0, 0)],
    "glossy":  [(1.0, 0, 0, "dark", 0, 0), (.90, .05, .06, "rim", 0, 0), (.74, .11, .13, "body", 0, 0),
                (.44, .22, .26, "lite", 0, 0), (.20, .34, .40, "white", 0, 6), (.12, -.38, -.44, "lite", 0, 4)],
    "metal":   [(1.0, 0, 0, "dark", 0, 0), (.90, .03, .04, "steel", 0, 0), (.62, .10, .13, "lite", 0, 0),
                (.50, .01, .02, "body", 0, 0), (.20, .32, .38, "white", 0, 6)],
    "pearl":   [(1.0, 0, 0, "body", 0, 0), (.86, .07, .09, "lite", 0, 0), (.56, .16, .19, "spec", 0, 0),
                (.22, .30, .34, "white", 0, 6)],
    "neon":    [(.92, 0, 0, "body", .26, 0), (.30, 0, 0, "lite", 0, 6)],
    "outline": [(.90, 0, 0, "body", .20, 0)],
    "glass":   [(.94, 0, 0, "lite", .12, 0), (.24, .32, .36, "white", 0, 6), (.13, -.34, -.38, "spec", 0, 4)],
    "bubble":  [(.94, 0, 0, "body", .09, 0), (.20, .38, .42, "white", 0, 6)],
    "3d": None, "marble": None, "image": None,          # shaded sprites
}
GLASSY = {"glass": 0.38, "bubble": 0.16}                  # fill opacity
BALL_SHAPES = ["circle", "square", "diamond", "triangle", "hexagon", "star", "heart", "pentagon", "cross", "sparkle"]
COLOR_BY = ["radius", "angle", "x", "z", "diagonal", "bands", "spiral", "checker", "random", "height", "single"]
BG_STYLES = ["gradient", "solid", "radial", "stars", "bokeh", "aurora", "sunburst", "horizon", "image"]
ALL_DESIGNS = BASE_DESIGNS + ["wood", "marble", "waves", "spiral", "triangles", "brick", "target"]
ALL_BASES = list(BASE_SHAPES) + sorted(set(SHAPES) - set(BASE_SHAPES))
LATTICES = ["auto", "square", "polar", "hex", "spiral"]

THEMES = {
    "classic": {},
    "neon-night": dict(palette="neon", ball_style="neon", bloom=1.5, bg_top="#05010f", bg_bottom="#000000",
                       base_color="#14141c", base_line_color="#3a2b6e", base_line_color2="#7a4dff", base_rim_color="#b98cff",
                       sounds="crystal,glass,chime", bg_style="stars"),
    "candy": dict(palette="candy", ball_style="glossy", bg_style="radial", bg_top="#c4568f", bg_bottom="#35174f",
                  base_color="#e6d3e2", base_design="dots", bloom=0.25, sounds="bubble,plastic,water,kalimba",
                  floor_glow=0.25),
    "daylight": dict(palette="marbles", ball_style="3d", bg_top="#eef4fb", bg_bottom="#c3d0e0", base_color="#f6f4ef",
                     bloom=0.0, floor_glow=0.0, vignette=0.25, glow_bg=0.0, sounds="wood,marimba,ceramic",
                     text_color="#1a2030", shadow=0.7),
    "paper": dict(palette="ink", ball_style="flat", bg_style="solid", bg_top="#f3ecdc", base_color="#e9e0ca",
                  base_line_color="#c4b593", base_line_color2="#a8956d", bloom=0.0, floor_glow=0.0, vignette=0.3,
                  glow_bg=0.0, grain=4.0, sounds="felt,wood,thock", text_color="#2a2418"),
    "woodshop": dict(palette="gold", ball_style="marble", bg_style="radial", bg_top="#5a3a22", bg_bottom="#140b05",
                     base_design="wood", base_color="#a8713f", bloom=0.2, floor_glow=0.1, sounds="wood,marimba,xylophone"),
    "marble-hall": dict(palette="mono", ball_style="metal", base_design="marble", base_color="#c4c7ce",
                        bg_style="radial", bg_top="#3b414f", bg_bottom="#07090d", bloom=0.35, floor_glow=0.1,
                        sounds="glass,ceramic,metal", reflection=0.35),
    "synthwave": dict(palette="synthwave", bg_style="horizon", bg_top="#14052e", bg_bottom="#3d0a4f",
                      base_color="#160b33", base_line_color="#ff2e97", base_line_color2="#2bd9ff",
                      base_rim_color="#2bd9ff", bloom=1.3, sounds="retro,crystal,boing"),
    "ocean": dict(palette="ocean", ball_style="glass", bg_style="bokeh", bg_top="#05364f", bg_bottom="#010b18",
                  base_design="waves", base_color="#0d3b52", sounds="water,bubble,glass", reflection=0.3),
    "galaxy": dict(palette="galaxy", bg_style="stars", bg_top="#0b0524", bg_bottom="#010108", base_design="spiral",
                   base_color="#1c1a33", bloom=1.4, sounds="chime,bell,crystal", trail=4),
    "luxury": dict(palette="gold", ball_style="metal", bg_style="radial", bg_top="#2a2010", bg_bottom="#000000",
                   base_color="#151515", base_line_color="#6b5418", base_line_color2="#d9b24a",
                   base_rim_color="#ffd66b", base_design="target", reflection=0.45, sounds="piano,bell,kalimba"),
    "retro-pixel": dict(palette="fire", ball_shape="square", ball_style="flat", base_design="checker",
                        base_color="#303450", sounds="retro", bg_style="solid", bg_top="#14142a", bloom=0.6),
    "love": dict(palette="rose", ball_shape="heart", ball_style="glossy", bg_style="bokeh", bg_top="#4a0d2e",
                 bg_bottom="#12020c", base_color="#5a3045", sounds="kalimba,marimba,bubble", ball_size=1.15),
    "cyberpunk": dict(palette="neon", ball_style="neon", bg_style="horizon", bg_top="#0a021c", bg_bottom="#1e0538",
                      base_design="hex", base_color="#110926", base_line_color="#00f5ff", base_line_color2="#ff2bd6",
                      base_rim_color="#00f5ff", bloom=1.45, floor_glow=0.95, sounds="crystal,retro,bell"),
    "aurora-ice": dict(palette="ice", ball_style="glass", bg_style="aurora", bg_top="#041c2c", bg_bottom="#020912",
                       base_design="waves", base_color="#0b283b", base_rim_color="#7ce8ff",
                       bloom=1.1, floor_glow=0.7, reflection=0.35, sounds="crystal,glass,chime"),
    "volcanic": dict(palette="fire", ball_style="glow", bg_style="radial", bg_top="#2e0a04", bg_bottom="#070201",
                     base_design="triangles", base_color="#1c0905", base_line_color="#ff5e1a", base_rim_color="#ffae33",
                     bloom=1.35, floor_glow=0.9, sounds="marimba,thock,wood"),
    "emerald-matrix": dict(palette="lime", ball_style="neon", bg_style="stars", bg_top="#02170e", bg_bottom="#000503",
                           base_design="grid", base_color="#061f14", base_line_color="#00e676", base_rim_color="#69f0ae",
                           bloom=1.25, floor_glow=0.85, sounds="kalimba,crystal,marimba"),
    "vapor-sunset": dict(palette="sunset", ball_style="glossy", bg_style="sunburst", bg_top="#2b0c3b", bg_bottom="#0b0314",
                         base_design="radial", base_color="#1d0d2e", base_rim_color="#ff7eb3",
                         bloom=1.15, floor_glow=0.75, sounds="marimba,kalimba,piano"),
}


def palette_colors(a):
    """-> (gradient stops [(K,3) RGB], compression tint, floor glow colour)"""
    if a.ball_colors:
        stops = [rgb(c) for c in (a.ball_colors if isinstance(a.ball_colors, list) else a.ball_colors.split(";" if ";" in a.ball_colors else ",")) ]
        cool = stops[-1]
    elif a.palette in PALETTES:
        c0, c1, cool = PALETTES[a.palette]
        stops, cool = [rgb(c0), rgb(c1)], rgb(cool)
    else:
        stops = [rgb(c) for c in MORE_PALETTES[a.palette]]
        cool = stops[-1]
    if len(stops) == 1:
        stops = stops * 2
    if a.reverse_colors:
        stops = stops[::-1]
    glow = rgb(a.floor_glow_color) if a.floor_glow_color else (rgb(PALETTES[a.palette][1]) if a.palette in PALETTES and not a.ball_colors else stops[len(stops) // 2])
    return np.stack(stops), cool, glow


def gradient(stops, t):
    """t in 0..1 -> colours, piecewise linear through the stops"""
    x = np.clip(t, 0, 1) * (len(stops) - 1)
    i = np.minimum(x.astype(int), len(stops) - 2)
    f = (x - i)[:, None]
    return stops[i] * (1 - f) + stops[i + 1] * f


def hue_rotate(col, turns):
    a = 2 * math.pi * turns
    c, s = math.cos(a), math.sin(a)
    k = (1 - c) / 3.0
    q = math.sqrt(1 / 3.0) * s
    M = np.array([[c + k, k - q, k + q], [k + q, c + k, k - q], [k - q, k + q, c + k]], np.float32)
    return np.clip(col @ M.T, 0, 255)


def unit_shape(name):
    """ball outline in screen coords (y down), radius ~1"""
    if name in ("square",):
        return np.array([[-.86, -.86], [.86, -.86], [.86, .86], [-.86, .86]])
    if name == "diamond":
        return np.array([[0, -1.2], [1.0, 0], [0, 1.2], [-1.0, 0]])
    if name in ("triangle", "hexagon", "pentagon"):
        n = {"triangle": 3, "hexagon": 6, "pentagon": 5}[name]
        a = np.radians(-90 + 360 * np.arange(n) / n)
        return np.c_[np.cos(a), np.sin(a)] * (1.3 if n == 3 else 1.08)
    p = SHAPES[name](2.3, 2.3)[0].copy()
    p[:, 1] *= -1
    if len(p) > 40:
        p = p[::len(p) // 36]
    return p


# =============================================================================
# 7.  BASE SLAB  (shape + surface design) and CAMERA
# =============================================================================
def make_base_outline(kind, sheet, margin=1.14):
    """returns contour (K,2) of the slab top, guaranteed to contain the whole sheet"""
    if kind == "match":
        outs = [c for c in sheet.outline]
        # outer contours only (even depth)
        keep = [c for i, c in enumerate(outs)
                if sum(inside_evenodd(c[:1], [o])[0] for j, o in enumerate(outs) if j != i) % 2 == 0]
        base = keep[0] if len(keep) == 1 else max(keep, key=lambda c: abs(np.ptp(c[:, 0]) * np.ptp(c[:, 1])))
    elif kind == "rounded":
        base = SHAPES["squircle"](2, 2)[0]
    else:
        base = SHAPES[kind](2, 2 if kind != "oval" else 1.4)[0]
        if kind not in BASE_SHAPES:
            base = base * np.array([1.0, -1.0])
    pts = sheet.R
    lo, hi = 0.2, 400.0
    for _ in range(40):                     # smallest scale that contains every particle
        mid = (lo + hi) / 2
        if inside_evenodd(pts, [base * mid]).all():
            hi = mid
        else:
            lo = mid
    sc = hi * margin
    base = base * sc
    # dense resample for smooth edges / texture
    seg = np.linalg.norm(np.diff(np.vstack([base, base[:1]]), axis=0), axis=1)
    if seg.max() > 1.5:
        out = []
        for a, b in zip(base, np.roll(base, -1, 0)):
            k = max(1, int(np.hypot(*(b - a)) / 1.2))
            out.append(a + (b - a) * (np.arange(k) / k)[:, None])
        base = np.vstack(out)
    return base


def base_colors(a):
    """surface colours (RGB). The defaults reproduce the original grey slab."""
    if a.base_color:
        f = rgb(a.base_color)
        if f.mean() < 60:
            c = dict(fill=f, line=f + 18, mid=f + 28, dot=f + 22, hi=f + 55)
        else:
            c = dict(fill=f, line=f * .66, mid=f * .84, dot=f * .78, hi=f * 1.22)
        c["side"], c["rim"] = f * .96, f * 1.5
    else:
        c = {k: rgb(v) for k, v in dict(fill="94,98,100", line="62,64,66", mid="79,82,84", dot="73,76,78",
                                        hi="117,120,122", side="90,94,96", rim="145,148,150").items()}
    if a.base_line_color:
        c["line"] = c["mid"] = c["dot"] = rgb(a.base_line_color)
    if a.base_line_color2:
        c["hi"] = rgb(a.base_line_color2)
    if a.base_side_color:
        c["side"] = rgb(a.base_side_color)
    if a.base_rim_color:
        c["rim"] = rgb(a.base_rim_color)
    return {k: np.clip(v, 0, 255) for k, v in c.items()}


def draw_texture(design, E, T, C, spacing=1.0, image=None):
    """top-surface texture covering [-E,E]^2 in the xz plane"""
    ppu = T / (2 * E)
    img = np.full((T, T, 3), bgr_t(C["fill"]), np.float32)
    if image:
        pic = cv2.imread(image, cv2.IMREAD_COLOR)
        if pic is None:
            sys.exit(f"could not read --base-image {image}")
        h, w = pic.shape[:2]
        m = min(h, w)
        pic = pic[(h - m) // 2:(h + m) // 2, (w - m) // 2:(w + m) // 2]
        return cv2.resize(pic, (T, T), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[0:T, 0:T].astype(np.float32)
    rr = np.hypot(xx - T / 2, yy - T / 2) / (T / 2)
    img *= (1.06 - 0.16 * rr ** 2)[..., None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    def P(x, z):
        return (int(round((x + E) * ppu * 16)), int(round((z + E) * ppu * 16)))
    ln, hi, mid, dot = (bgr_t(C[k]) for k in ("line", "hi", "mid", "dot"))
    thin = max(1, int(round(0.07 * ppu)))
    sp = spacing
    def line(p, q, col, w):
        cv2.line(img, P(*p), P(*q), col, w, cv2.LINE_AA, 4)
    def circle(r, col, w):
        cv2.circle(img, P(0, 0), int(r * ppu * 16), col, w, cv2.LINE_AA, 4)
    if design == "grid":
        k = int(E / sp)
        for j in range(-k, k + 1):
            major = j % 5 == 0
            col = hi if major else mid
            line((j * sp, -E), (j * sp, E), col, thin + (1 if major else 0))
            line((-E, j * sp), (E, j * sp), col, thin + (1 if major else 0))
    elif design == "checker":
        c = 4.0 * sp
        n = int(E / c) + 1
        for i in range(-n, n):
            for j in range(-n, n):
                if (i + j) % 2 == 0:
                    cv2.rectangle(img, P(i * c, j * c), P((i + 1) * c, (j + 1) * c), mid, -1, cv2.LINE_8, 4)
    elif design in ("rings", "radial"):
        for r in np.arange(2.5 * sp, E * 1.5, 2.5 * sp):
            circle(r, ln if design == "rings" else mid, thin + 1)
        if design == "radial":
            for a in np.radians(np.arange(0, 360, 15)):
                line((0, 0), (E * 1.5 * math.cos(a), E * 1.5 * math.sin(a)), ln, thin)
    elif design in ("hex", "triangles"):
        s = 2.0 * sp
        if design == "hex":
            for row in range(-int(E / (s * 0.87)) - 2, int(E / (s * 0.87)) + 3):
                for col in range(-int(E / (s * 1.5)) - 2, int(E / (s * 1.5)) + 3):
                    cx = col * 1.5 * s
                    cz = row * 1.732 * s + (0.866 * s if col % 2 else 0)
                    pts = np.array([P(cx + s * math.cos(math.radians(60 * k)), cz + s * math.sin(math.radians(60 * k))) for k in range(6)], np.int32)
                    cv2.polylines(img, [pts], True, ln, thin + 1, cv2.LINE_AA, 4)
        else:
            for ang in (0, 60, 120):
                c, sn = math.cos(math.radians(ang)), math.sin(math.radians(ang))
                for off in np.arange(-int(1.5 * E / (s * 1.7)) - 1, int(1.5 * E / (s * 1.7)) + 2) * s * 1.7:
                    line((-2 * E * c - off * sn, -2 * E * sn + off * c), (2 * E * c - off * sn, 2 * E * sn + off * c), ln, thin + 1)
    elif design == "dots":
        for x in np.arange(-E, E, 1.5 * sp):
            for z in np.arange(-E, E, 1.5 * sp):
                cv2.circle(img, P(x, z), int(0.17 * ppu * 16), dot, -1, cv2.LINE_AA, 4)
    elif design == "stripes":
        for k in np.arange(-3 * E, 3 * E, 3.0 * sp):
            line((k - E, -E), (k + E, E), mid, max(1, int(1.2 * sp * ppu)))
    elif design == "brick":
        h, w = 2.0 * sp, 4.0 * sp
        for r, z in enumerate(np.arange(-E, E, h)):
            line((-E, z), (E, z), ln, thin + 1)
            for x in np.arange(-E - (w / 2 if r % 2 else 0), E, w):
                line((x, z), (x, z + h), ln, thin + 1)
    elif design in ("waves", "spiral"):
        if design == "waves":
            x = np.linspace(-E, E, 300)
            for k, z0 in enumerate(np.arange(-E, E, 2.2 * sp)):
                pts = np.array([P(xx_, z0 + 0.6 * sp * math.sin(xx_ * 0.9 / sp + k * 0.6)) for xx_ in x], np.int32)
                cv2.polylines(img, [pts], False, mid if k % 3 else hi, thin + 1, cv2.LINE_AA, 4)
        else:
            th = np.linspace(0, 1.5 * E / (3.0 * sp) * 2 * math.pi, 3000)
            for arm in range(3):
                r = th * 3.0 * sp / (2 * math.pi)
                pts = np.array([P(rr_ * math.cos(t_ + arm * 2.094), rr_ * math.sin(t_ + arm * 2.094)) for rr_, t_ in zip(r, th)], np.int32)
                cv2.polylines(img, [pts], False, hi if arm == 0 else mid, thin + 1, cv2.LINE_AA, 4)
    elif design == "target":
        for k, r in enumerate(np.arange(E * 1.45, 0, -3.0 * sp)):
            circle(r, mid if k % 2 else bgr_t(C["fill"]), -1)
            circle(r, hi, thin)
    elif design in ("wood", "marble"):
        rs = np.random.RandomState(5)
        def noise(cx, cy):
            z = rs.rand(cy, cx).astype(np.float32)
            return cv2.resize(z, (T, T), interpolation=cv2.INTER_CUBIC)
        base = img.astype(np.float32)
        if design == "wood":
            n = noise(6, 24) * 1.0 + noise(12, 60) * 0.4
            grain = np.abs(np.sin((yy / ppu) * 1.6 / sp + n * 9))
            out = base * (0.80 + 0.30 * grain + 0.12 * noise(10, 300) - 0.06)[..., None]
            for j, x in enumerate(np.linspace(0, T, max(2, int(2 * E / (6 * sp))) + 1)):
                out[max(int(x) - 2, 0):int(x) + 2] *= 0.6
        else:
            n = noise(5, 5) * 1.0 + noise(12, 12) * 0.5 + noise(40, 40) * 0.2
            vein = 1 - np.abs(np.sin((xx + yy * 0.6) / ppu * 0.35 / sp + n * 8))
            k = (np.clip(vein, 0, 1) ** 7)[..., None]
            out = base * (1 - 0.7 * k) + np.array(mid, np.float32) * 0.7 * k
        img = np.clip(out, 0, 255).astype(np.uint8)
    return img


class Camera:
    def __init__(self, yaw, pitch, dist, target):
        y, p = math.radians(yaw), math.radians(pitch)
        self.target = np.asarray(target, float)
        d = np.array([math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)])
        self.pos = self.target + dist * d
        f = -d
        r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r)
        u = np.cross(r, f)
        self.f, self.r, self.u = f, r, u
        self.s, self.ox, self.oy = 1.0, 0.0, 0.0

    def unit(self, P):
        q = P - self.pos
        z = q @ self.f
        return (q @ self.r) / z, -(q @ self.u) / z, z

    def fit(self, pts, W, H_, mx=0.06, mt=0.07, mb=0.07):
        u, v, _ = self.unit(pts)
        sx = W * (1 - 2 * mx) / (u.max() - u.min())
        sy = H_ * (1 - mt - mb) / (v.max() - v.min())
        self.s = min(sx, sy)
        self.ox = W / 2 - self.s * (u.max() + u.min()) / 2
        self.oy = H_ * mt + (H_ * (1 - mt - mb) - self.s * (v.max() - v.min())) / 2 - self.s * v.min()

    def px(self, P):
        u, v, z = self.unit(P)
        return self.ox + self.s * u, self.oy + self.s * v, z


# =============================================================================
# 8.  RENDERER
# =============================================================================
class Renderer:
    def __init__(self, sheet, pos, W, H_, args, hits):
        a = args
        self.a, self.W, self.Ht, self.sheet, self.pos = a, W, H_, sheet, pos
        self.tint = a.physics == 'cloth'
        self.stops, cool, glow = palette_colors(a)
        self.cool, self.glow_rgb = cool, glow
        self.S = W / 720.0
        N = sheet.N
        rs = np.random.RandomState(21)
        self.rand = rs.rand(N)
        # seconds since each ball last landed (for flashes / ripples / squash)
        t_h, i_h, _ = hits
        last = np.full((len(pos), N), -1e9, np.float32)
        fi = np.ceil(t_h * a.fps - 1e-6).astype(int)
        ok = fi < len(pos)
        np.maximum.at(last, (fi[ok], i_h[ok]), t_h[ok].astype(np.float32))
        last = np.maximum.accumulate(last, axis=0)
        self.age = np.arange(len(pos), dtype=np.float32)[:, None] / a.fps - last
        centre = int(np.argmin(sheet.rho_max))
        self.wave_t = np.sort(t_h[i_h == centre])
        # --- slab
        self.base = None if a.no_base else make_base_outline(a.base, sheet, a.base_margin)
        outline = self.base if self.base is not None else make_base_outline("match", sheet, a.base_margin)
        self.thick = a.base_thickness
        self.E = float(np.abs(outline).max()) * 1.02
        self.C = base_colors(a)
        if self.base is not None:
            self.tex = draw_texture(a.base_design, self.E, 1536, self.C, a.grid_spacing, a.base_image)
        # --- camera: static like the reels, unless --orbit / --zoom-end are used
        samp = pos[::3].reshape(-1, 3)
        top = np.c_[outline[:, 0], np.zeros(len(outline)), outline[:, 1]]
        bot = np.c_[outline[:, 0], np.full(len(outline), -self.thick), outline[:, 1]]
        self.fit_pts = np.vstack([samp, top, bot]) if self.base is not None else samp
        self.target = (0, BOUNCE_HEIGHT * 0.25, 0)
        self.animated = a.orbit != 0 or a.zoom_end is not None
        mx = a.margin if a.margin is not None else (0.05 if W < H_ else 0.07)
        self.margins = dict(mx=mx, mt=0.13 if (a.title or a.subtitle) else 0.06,
                            mb=0.11 if a.caption else 0.06)
        if a.orbit:
            fits = []
            for dy in np.linspace(0, a.orbit * a.duration, 25):
                c = Camera(a.yaw + dy, a.pitch, a.distance, self.target)
                c.fit(self.fit_pts, W, H_, **self.margins)
                fits.append((c.s, c.ox, c.oy))
            f = np.array(fits)
            self.orbit_fit = (f[:, 0].min(), np.median(f[:, 1]), np.median(f[:, 2]))
        self.cam = self.camera_at(0.0)
        self.bg = self.make_background()
        self.scene = None if self.animated else self.make_scene(self.cam)
        self.light_scene = bool(self.bg.mean() > 110 or (self.base is not None and self.C["fill"].mean() > 150)
                                or a.bg_image or a.base_image)
        self.lw, self.lh = W // 4, H_ // 4
        self.light = np.array([-0.40, 0.80, 0.45])
        if a.light_angle is not None:
            t = math.radians(a.light_angle)
            self.light = np.array([math.sin(t) * 0.6, 0.80, math.cos(t) * 0.6])
        self.light /= np.linalg.norm(self.light)
        # vignette
        yy, xx = np.mgrid[0:H_, 0:W].astype(np.float32)
        v = np.hypot((xx - W / 2) / (W * 0.75), (yy - H_ / 2) / (H_ * 0.75))
        vig = np.clip(1.08 - 0.55 * v ** 2, 0.45, 1.0)
        if a.vignette != 1.0:
            vig = np.clip(1 - a.vignette * (1 - vig), 0.0, 1.0)
        self.vig = vig.astype(np.float32)[..., None]
        # ball shape / sprites / colour coordinates
        self.shape_pts = None if a.ball_shape == "circle" else unit_shape(a.ball_shape)
        self.sprites = {}
        self.picture = None
        if a.ball_image:
            pic = cv2.imread(a.ball_image, cv2.IMREAD_UNCHANGED)
            if pic is None:
                sys.exit(f"could not read --ball-image {a.ball_image}")
            if pic.ndim == 2:
                pic = cv2.cvtColor(pic, cv2.COLOR_GRAY2BGRA)
            if pic.shape[2] == 3:
                pic = cv2.cvtColor(pic, cv2.COLOR_BGR2BGRA)
            self.picture = pic
        self.t_color = self.color_coordinate()
        self.img_colors = None
        if a.color_image:
            pic = cv2.imread(a.color_image, cv2.IMREAD_COLOR)
            if pic is None:
                sys.exit(f"could not read --color-image {a.color_image}")
            R = sheet.R
            mn, mxx = R.min(0), R.max(0)
            uv = (R - mn) / np.maximum(mxx - mn, 1e-9)
            px_ = (uv[:, 0] * (pic.shape[1] - 1)).astype(int)
            py_ = (uv[:, 1] * (pic.shape[0] - 1)).astype(int)
            self.img_colors = pic[py_, px_][:, ::-1].astype(np.float32)
        self.text_layer = self.make_text()

    # ------------------------------------------------------------------
    def camera_at(self, t):
        a = self.a
        yaw = a.yaw + a.orbit * t
        cam = Camera(yaw, a.pitch, a.distance, self.target)
        if a.orbit:
            cam.s, cam.ox, cam.oy = self.orbit_fit
        else:
            cam.fit(self.fit_pts, self.W, self.Ht, **self.margins)
        z = a.zoom
        if a.zoom_end is not None:
            z = a.zoom + (a.zoom_end - a.zoom) * float(smooth01(t / a.duration))
        if z != 1.0:
            cam.s *= z
            cam.ox = self.W / 2 + (cam.ox - self.W / 2) * z
            cam.oy = self.Ht / 2 + (cam.oy - self.Ht / 2) * z
        return cam

    def make_background(self):
        a, W, H_ = self.a, self.W, self.Ht
        yy, xx = np.mgrid[0:H_, 0:W].astype(np.float32)
        t = yy / H_
        top_c = rgb(a.bg_top or "8,10,40")[::-1]
        bot_c = rgb(a.bg_bottom or "4,5,20")[::-1]
        style = "image" if a.bg_image else a.bg_style
        rs = np.random.RandomState(3)
        bg = np.zeros((H_, W, 3), np.float32)
        if style == "image":
            pic = cv2.imread(a.bg_image or "", cv2.IMREAD_COLOR)
            if pic is None:
                sys.exit(f"could not read --bg-image {a.bg_image}")
            sc = max(W / pic.shape[1], H_ / pic.shape[0])
            pic = cv2.resize(pic, (int(math.ceil(pic.shape[1] * sc)), int(math.ceil(pic.shape[0] * sc))), interpolation=cv2.INTER_AREA)
            y0, x0 = (pic.shape[0] - H_) // 2, (pic.shape[1] - W) // 2
            bg[:] = pic[y0:y0 + H_, x0:x0 + W] * a.bg_dim
            if a.bg_blur > 0:
                bg = cv2.GaussianBlur(bg, (0, 0), a.bg_blur)
        elif style == "solid":
            bg[:] = top_c
        elif style == "radial":
            r = np.clip(np.hypot(xx - W / 2, yy - H_ * 0.45) / (0.65 * max(W, H_)), 0, 1)[..., None]
            bg[:] = top_c * (1 - r) + bot_c * r
        else:
            bg[:] = top_c * (1 - t[..., None]) + bot_c * t[..., None]
        accent = self.stops[:, ::-1]
        S = self.S
        if style == "stars":
            for _ in range(int(W * H_ / 2600)):
                x, y, b = rs.randint(W), rs.randint(H_), rs.rand() ** 3
                col = tuple(float(v) for v in bg[y, x] * (1 - b) + np.array([255, 245, 240]) * b)
                cv2.circle(bg, (x * 16, y * 16), int((0.5 + 1.4 * b) * S * 16), col, -1, cv2.LINE_AA, 4)
        elif style == "bokeh":
            layer = np.zeros_like(bg)
            for k in range(46):
                col = tuple(float(v) for v in accent[rs.randint(len(accent))] * rs.uniform(.12, .38))
                cv2.circle(layer, (rs.randint(W), rs.randint(H_)), int(rs.uniform(12, 80) * S), col, -1, cv2.LINE_AA)
            bg += cv2.GaussianBlur(layer, (0, 0), 7 * S)
        elif style == "aurora":
            for k in range(3):
                col = accent[k * (len(accent) - 1) // 2]
                cy = H_ * (0.18 + 0.2 * k) + H_ * 0.07 * np.sin(xx / W * (4 + k) + k * 2)
                band = np.exp(-((yy - cy) / (H_ * 0.07)) ** 2)
                band *= 0.6 + 0.4 * np.sin(xx / W * 23 + k)
                bg += band[..., None] * col * 0.22
        elif style == "sunburst":
            ang = np.arctan2(yy - H_ * 0.45, xx - W / 2)
            ray = (np.sin(ang * 16) > 0).astype(np.float32)
            ray = cv2.GaussianBlur(ray, (0, 0), 1.0)
            bg += ray[..., None] * 14
        elif style == "horizon":
            hz = int(H_ * 0.34)
            sun = np.zeros_like(bg)
            cv2.circle(sun, (W // 2, hz), int(W * 0.24), tuple(float(v) for v in accent[0]), -1, cv2.LINE_AA)
            for k in range(8):
                y = hz - int(W * 0.12) + int(k * W * 0.035)
                sun[y:y + max(1, int((k + 1) * 1.3 * S))] = 0
            sun[hz:] = 0
            bg = np.where(sun.sum(2, keepdims=True) > 0, sun, bg)
            col = tuple(float(v) for v in accent[min(1, len(accent) - 1)] * 0.6)
            for k in range(1, 16):
                y = int(hz + (H_ - hz) * (k / 15.0) ** 2)
                cv2.line(bg, (0, y), (W, y), col, max(1, int(S)), cv2.LINE_AA)
            for k in range(-9, 10):
                cv2.line(bg, (W // 2 + int(k * W * 0.05), hz), (W // 2 + int(k * W * 0.35), H_), col, max(1, int(S)), cv2.LINE_AA)
        cx, cy, _ = self.cam.px(np.array([[0, BOUNCE_HEIGHT * 0.45, 0]]))
        rg = np.hypot(xx - cx[0], (yy - cy[0]) * 0.8) / (0.75 * max(W, H_ * 0.6))
        gcol = rgb(a.bg_glow_color)[::-1] / 255.0 if a.bg_glow_color else np.array([1.0, 0.45, 0.55], np.float32)
        bg += (np.exp(-rg ** 2 * 3.0) * 22 * a.glow_bg)[..., None] * gcol
        bg += np.random.RandomState(3).randn(H_, W, 1).astype(np.float32) * a.grain
        return np.clip(bg, 0, 255).astype(np.float32)

    def make_scene(self, cam):
        """background + slab (everything that doesn't move)"""
        W, H_, S, base = self.W, self.Ht, self.S, self.base
        img = self.bg.copy().astype(np.uint8)
        gx, gy, _ = cam.px(np.c_[self.pos[0][:, 0], np.zeros(self.sheet.N), self.pos[0][:, 2]])
        hull = cv2.convexHull(np.c_[gx / 4, gy / 4].astype(np.float32))
        sc = dict(img=img, dens0=self.sheet.N / max(cv2.contourArea(hull), 50.0), roi=None)
        if base is None:
            return sc
        top = np.c_[base[:, 0], np.zeros(len(base)), base[:, 1]]
        bot = np.c_[base[:, 0], np.full(len(base), -self.thick), base[:, 1]]
        # --- slab sides (extruded outline)
        tpx = np.stack(cam.px(top)[:2], 1)
        bpx = np.stack(cam.px(bot)[:2], 1)
        cam_dir = np.array([cam.pos[0], cam.pos[2]])
        faces = []
        for k in range(len(base)):
            a, b = base[k], base[(k + 1) % len(base)]
            e = b - a
            nrm = np.array([e[1], -e[0]]); nl = np.linalg.norm(nrm)
            if nl < 1e-9:
                continue
            nrm /= nl
            # make normal point away from the centre
            if nrm @ ((a + b) / 2) < 0:
                nrm = -nrm
            vis = nrm @ cam_dir
            if vis <= 0:
                continue
            dz = np.mean([cam.unit(np.array([[a[0], 0, a[1]]]))[2][0], cam.unit(np.array([[b[0], 0, b[1]]]))[2][0]])
            faces.append((dz, k, (k + 1) % len(base), float(vis / np.linalg.norm(cam_dir)), nrm))
        faces.sort(key=lambda f_: -f_[0])
        light = np.array([-0.55, 0.45]); light /= np.linalg.norm(light)
        side = self.C["side"][::-1]
        for _, k, k2, vis, nrm in faces:
            shade = 0.50 + 0.30 * max(0.0, float(nrm @ light)) + 0.12 * vis
            col = tuple(int(c * shade) for c in side)
            poly = np.array([tpx[k], tpx[k2], bpx[k2], bpx[k]]) * 16
            cv2.fillPoly(img, [poly.astype(np.int32)], col, cv2.LINE_AA, 4)
        # --- top surface: texture warped by an exact plane homography
        T, E = 1536, self.E
        corners = np.array([[-E, 0, -E], [E, 0, -E], [E, 0, E], [-E, 0, E]], float)
        dst = np.stack(cam.px(corners)[:2], 1).astype(np.float32)
        src = np.array([[0, 0], [T, 0], [T, T], [0, T]], np.float32)
        M = cv2.getPerspectiveTransform(src, dst * 2)
        warped = cv2.warpPerspective(self.tex, M, (W * 2, H_ * 2), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        warped = cv2.resize(warped, (W, H_), interpolation=cv2.INTER_AREA).astype(np.float32)
        mask = np.zeros((H_, W), np.uint8)
        cv2.fillPoly(mask, [(tpx * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        x0, y0 = max(int(tpx[:, 0].min()) - 3, 0), max(int(tpx[:, 1].min()) - 3, 0)
        x1, y1 = min(int(tpx[:, 0].max()) + 4, W), min(int(tpx[:, 1].max()) + 4, H_)
        if x1 <= x0 or y1 <= y0:
            return sc
        sc["roi"] = (y0, y1, x0, x1)
        sc["top"] = warped[y0:y1, x0:x1]
        sc["mask"] = (mask[y0:y1, x0:x1].astype(np.float32) / 255.0)[..., None]
        # rim highlight on the top edge
        if self.a.rim > 0:
            cv2.polylines(img, [(tpx * 16).astype(np.int32)], True, bgr_t(self.C["rim"]), max(1, int(1.4 * S * self.a.rim)), cv2.LINE_AA, 4)
        return sc

    def color_coordinate(self):
        """0..1 position of every ball inside the colour gradient"""
        a, sh = self.a, self.sheet
        R = sh.R
        x = (R[:, 0] - R[:, 0].min()) / max(np.ptp(R[:, 0]), 1e-9)
        z = (R[:, 1] - R[:, 1].min()) / max(np.ptp(R[:, 1]), 1e-9)
        ang = (np.arctan2(R[:, 1], R[:, 0]) / (2 * np.pi)) % 1.0
        k = a.color_by
        if k == "radius":
            return np.clip(np.clip(sh.rho, 0, 1.05) ** 1.35, 0, 1)
        if k == "angle":
            return 1 - np.abs(2 * ang - 1)
        if k == "x":
            return x
        if k == "z":
            return z
        if k == "diagonal":
            return (x + z) / 2
        if k == "bands":
            return 1 - np.abs((sh.rho_max * a.color_repeat) % 2 - 1)
        if k == "spiral":
            return 1 - np.abs(2 * ((ang + sh.rho_max * a.color_repeat / 2) % 1) - 1)
        if k == "checker":
            return ((np.floor(R[:, 0] / 3) + np.floor(R[:, 1] / 3)) % 2).astype(float)
        if k == "random":
            return (np.floor(self.rand * len(self.stops)) / max(len(self.stops) - 1, 1)).clip(0, 1)
        return np.zeros(sh.N)

    def ball_colors_at(self, P, t, fi):
        a, sh = self.a, self.sheet
        tc = self.t_color
        if a.color_by == "height":
            tc = np.clip((P[:, 1] - R_VIS) / BOUNCE_HEIGHT, 0, 1)
        if a.color_flow:
            tc = 1 - np.abs((tc + a.color_flow * t) % 2 - 1)
        col = self.img_colors.copy() if self.img_colors is not None else gradient(self.stops, tc)
        if a.hue_speed:
            col = hue_rotate(col, a.hue_speed * t / 360.0)
        # lighting from lattice normals
        u = P[sh.nR] - P[sh.nL]
        v = P[sh.nD] - P[sh.nU]
        nrm = np.cross(v, u)
        nl = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = nrm / np.maximum(nl, 1e-9)
        lam = np.abs(nrm @ self.light)
        col = col * ((1 - a.shading) + a.shading * lam)[:, None]
        if self.tint:
            d = P[sh.J] - P[sh.I]
            st = (np.linalg.norm(d, axis=1) / sh.L0 - 1.0)
            m0 = sh.T == 0
            N = sh.N
            acc = np.bincount(sh.I[m0], st[m0], N) + np.bincount(sh.J[m0], st[m0], N)
            cnt = np.bincount(sh.I[m0], minlength=N) + np.bincount(sh.J[m0], minlength=N)
            strain = acc / np.maximum(cnt, 1)
            comp = np.clip(-strain * 9, 0, 1)[:, None]
            ten = np.clip(strain * 9, 0, 1)[:, None]
            col = col * (1 - 0.55 * comp) + self.cool * 0.55 * comp
            col = col * (1 - 0.35 * ten) + 255 * 0.35 * ten
        if a.hit_flash > 0:
            f = (a.hit_flash * np.exp(-np.maximum(self.age[fi], 0) / 0.09))[:, None]
            col = col * (1 - f) + rgb(a.hit_color) * f
        return np.clip(col, 0, 255)

    # ------------------------------------------------------------------
    def sprite(self, r, color, variant, fx, fy):
        """cached shaded ball: (premultiplied BGR, inverse alpha) as uint16"""
        key = (r, color, variant, fx, fy)
        hit = self.sprites.get(key)
        if hit is not None:
            return hit
        rad = r / 2.0
        n = int(math.ceil(rad)) * 2 + 3
        c = n // 2
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        x = (xx - c - fx / 2.0) / rad
        y = (yy - c - fy / 2.0) / rad
        col = np.array(color, np.float32)
        if self.picture is not None:
            d = 2 * rad
            M = np.float32([[d / self.picture.shape[1], 0, c + fx / 2.0 - rad],
                            [0, d / self.picture.shape[0], c + fy / 2.0 - rad]])
            pm = self.picture.astype(np.float32)
            pm[..., :3] *= pm[..., 3:] / 255.0
            pm = cv2.resize(pm, (max(1, int(round(d * 2))),) * 2, interpolation=cv2.INTER_AREA)
            M = np.float32([[d / pm.shape[1], 0, c + fx / 2.0 - rad], [0, d / pm.shape[0], c + fy / 2.0 - rad]])
            out = cv2.warpAffine(pm, M, (n, n), flags=cv2.INTER_LINEAR)
            alpha = out[..., 3:] / 255.0
            rgb_ = out[..., :3]
            if self.a.image_tint > 0:
                rgb_ = rgb_ * (1 - self.a.image_tint + self.a.image_tint * col / 255.0)
        else:
            rr = np.hypot(x, y)
            alpha = np.clip((1 - rr) * rad + 0.5, 0, 1)[..., None]
            nz = np.sqrt(np.clip(1 - rr ** 2, 0, 1))
            dif = np.clip(-0.45 * x - 0.6 * y + 0.66 * nz, 0, 1)
            spec = np.clip(-0.30 * x - 0.40 * y + 0.866 * nz, 0, 1) ** 24
            body = col[None, None, :] * (0.28 + 0.85 * dif)[..., None]
            if self.a.ball_style == "marble":
                ph = variant * 1.7
                sw = np.sin(5 * (x * math.cos(ph) + y * math.sin(ph)) + 3.2 * np.sin(3 * (y * math.cos(ph) - x * math.sin(ph)) + ph))
                k = (np.clip(sw, 0, 1) ** 3 * 0.75)[..., None]
                body = body * (1 - k) + 245 * k
                body += (np.clip(0.3 * x + 0.5 * y, 0, 1) * (1 - nz * 0.4) * 0.8)[..., None] * col
            rim = ((1 - nz) ** 3 * 70)[..., None]
            out = np.clip(body + rim + spec[..., None] * 230, 0, 255)
            rgb_ = out * alpha
        a8 = np.clip(alpha * 255 + 0.5, 0, 255).astype(np.uint16)
        pm8 = np.clip(rgb_ * 255, 0, 65025 ).astype(np.uint16)
        pm8 = np.minimum(pm8, a8 * 255)
        res = (pm8, 255 - a8)
        if len(self.sprites) > 40000:
            self.sprites.clear()
        self.sprites[key] = res
        return res

    def draw_sprites(self, img, px, py, rad, bgr, order):
        H_, W = img.shape[:2]
        q = (np.clip(bgr, 0, 255) // 12 * 12 + 6).astype(int).clip(0, 255)
        C = [tuple(v) for v in q.tolist()]
        X2 = np.round(px * 2).astype(np.int64).tolist()
        Y2 = np.round(py * 2).astype(np.int64).tolist()
        R2 = np.maximum(np.round(rad * 2), 2).astype(int).tolist()
        for i in order:
            pm, inv = self.sprite(R2[i], C[i] if self.picture is None or self.a.image_tint > 0 else (0, 0, 0),
                                  i % 4 if self.a.ball_style == "marble" else 0, X2[i] & 1, Y2[i] & 1)
            n = pm.shape[0]
            x0, y0 = (X2[i] >> 1) - n // 2, (Y2[i] >> 1) - n // 2
            ax, ay = max(-x0, 0), max(-y0, 0)
            bx, by = min(n, W - x0), min(n, H_ - y0)
            if bx <= ax or by <= ay:
                continue
            roi = img[y0 + ay:y0 + by, x0 + ax:x0 + bx]
            roi[:] = ((roi * inv[ay:by, ax:bx] + pm[ay:by, ax:bx] + 127) // 255).astype(np.uint8)

    def draw_balls(self, img, P, cam, col, fi, t):
        a = self.a
        N = self.sheet.N
        px, py, z = cam.px(P)
        rad = cam.s * R_VIS * a.ball_size / z
        bgr = col[:, ::-1]
        order = np.argsort(-z).tolist()
        style = "image" if self.picture is not None else a.ball_style
        if style in ("3d", "marble", "image"):
            self.draw_sprites(img, px, py, rad, bgr, order)
            return
        need = {layer[3] for layer in STYLES[style]} | {"body"}
        tones = {"dark": lambda: bgr * 0.28, "rim": lambda: bgr * 0.55, "body": lambda: bgr,
                 "soft": lambda: bgr * 0.8 + 255 * 0.2, "lite": lambda: bgr * 0.6 + 255 * 0.4,
                 "spec": lambda: np.clip(bgr * 0.45 + 255 * 0.55, 0, 255), "white": lambda: bgr * 0.08 + 255 * 0.92,
                 "steel": lambda: bgr * 0.4 + 165 * 0.6}
        C = {k: tones[k]().astype(np.int32).tolist() for k in need}
        X = (px * 16).astype(np.int64).tolist(); Y = (py * 16).astype(np.int64).tolist()
        Rr = rad.tolist()
        circ, AA = cv2.circle, cv2.LINE_AA
        layers = STYLES[style]
        squash = None
        if a.squash > 0:
            k = a.squash * np.clip(1 - (P[:, 1] - R_VIS) / 3.0, 0, 1)
            squash = k.tolist()
        shp = self.shape_pts
        if shp is not None and a.ball_spin:
            th = math.radians(a.ball_spin * t)
            shp = shp @ np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])

        def put(target, x, y, r16, color, thick, sq):
            if shp is None:
                if sq > 0.01:
                    cv2.ellipse(target, (x, y + int(r16 * sq * 0.6)), (int(r16 * (1 + 0.5 * sq)), max(int(r16 * (1 - 0.6 * sq)), 1)),
                                0, 0, 360, color, thick, AA, 4)
                else:
                    circ(target, (x, y), r16, color, thick, AA, 4)
            else:
                p = shp * r16
                if sq > 0.01:
                    p = p * (1 + 0.5 * sq, 1 - 0.6 * sq) + (0, r16 * sq * 0.6)
                p = (p + (x, y)).astype(np.int32)
                if thick < 0:
                    cv2.fillPoly(target, [p], color, AA, 4)
                else:
                    cv2.polylines(target, [p], True, color, thick, AA, 4)

        if style in GLASSY:
            over = img.copy()
            for i in order:
                put(over, X[i], Y[i], int(max(Rr[i], 1) * 16), tuple(C["body"][i]), -1, squash[i] if squash else 0)
            al = GLASSY[style]
            cv2.addWeighted(over, al, img, 1 - al, 0, img)
        for i in order:
            r = Rr[i]
            x, y = X[i], Y[i]
            sq = squash[i] if squash else 0
            if r < 2.2:
                put(img, x, y, int(max(r, 0.9) * 16), tuple(C["body"][i]), -1, sq)
                continue
            r16 = int(r * 16)
            for size, dx, dy, tone, th, mn in layers:
                thick = -1 if th == 0 else max(1, int(round(r * th)))
                put(img, x - int(r16 * dx), y - int(r16 * dy), max(int(r16 * size), mn), tuple(C[tone][i]), thick, sq)

    # ------------------------------------------------------------------
    def frame(self, fi):
        a, sh, W, Ht = self.a, self.sheet, self.W, self.Ht
        t = fi / a.fps
        P = self.pos[fi].astype(np.float64)
        N = sh.N
        cam = self.camera_at(t) if self.animated else self.cam
        sc = self.scene if self.scene is not None else self.make_scene(cam)
        img = sc["img"].copy()
        col = self.ball_colors_at(P, t, fi)
        # ---- shadow + glow on the slab
        if sc["roi"] is not None:
            gx, gy, _ = cam.px(np.c_[P[:, 0], np.zeros(N), P[:, 2]])
            hgt = P[:, 1]
            ix = np.clip((gx / 4).astype(int), 0, self.lw - 1)
            iy = np.clip((gy / 4).astype(int), 0, self.lh - 1)
            idx = iy * self.lw + ix
            hm = float(np.clip(hgt.mean() / BOUNCE_HEIGHT, 0, 1))
            sig = 1.5 + 7.0 * hm
            shm = np.bincount(idx, np.exp(-hgt / 14.0), self.lw * self.lh).reshape(self.lh, self.lw).astype(np.float32)
            glm = np.bincount(idx, np.exp(-np.maximum(hgt - R_VIS, 0) / 2.6), self.lw * self.lh).reshape(self.lh, self.lw).astype(np.float32)
            shm = cv2.GaussianBlur(shm, (0, 0), sig)
            glm = cv2.GaussianBlur(glm, (0, 0), sig * 0.8 + 1.2)
            y0, y1, x0, x1 = sc["roi"]
            shm = 1 - np.exp(-shm / sc["dens0"] * 0.75)
            glm = 1 - np.exp(-glm / sc["dens0"] * 0.55)
            shm = cv2.resize(shm, (W, Ht), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1, None]
            glm = cv2.resize(glm, (W, Ht), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1, None]
            glow_col = np.array(self.glow_rgb[::-1], np.float32)
            if a.hue_speed:
                glow_col = hue_rotate(self.glow_rgb[None], a.hue_speed * t / 360.0)[0][::-1].astype(np.float32)
            lit = sc["top"] * (1 - 0.55 * a.shadow * shm)
            if self.C["fill"].mean() > 150 or a.base_image:      # light base: tint it, adding light would wash it out
                lit = lit + (glow_col - lit) * np.clip(0.30 * a.floor_glow * glm, 0, 1)
            else:
                lit = lit + glow_col * (0.42 * a.floor_glow * glm)
            roi = img[y0:y1, x0:x1].astype(np.float32)
            img[y0:y1, x0:x1] = np.clip(roi + (lit - roi) * sc["mask"], 0, 255).astype(np.uint8)
            if a.reflection > 0 or a.ripples > 0:
                over = img.copy()
                if a.reflection > 0:
                    mx_, my_, mz = cam.px(P * np.array([1.0, -1.0, 1.0]))
                    rr = cam.s * R_VIS * a.ball_size / mz
                    C = col[:, ::-1].astype(np.int32).tolist()
                    for i in np.argsort(-mz).tolist():
                        cv2.circle(over, (int(mx_[i] * 16), int(my_[i] * 16)), int(rr[i] * 16), tuple(C[i]), -1, cv2.LINE_AA, 4)
                    part = img[y0:y1, x0:x1].astype(np.float32)
                    k = sc["mask"] * a.reflection
                    img[y0:y1, x0:x1] = (part + (over[y0:y1, x0:x1] - part) * k).astype(np.uint8)
                    over = img.copy()
                if a.ripples > 0:
                    age = self.age[fi]
                    live = np.nonzero((age >= 0) & (age < 0.45))[0]
                    sel = live[self.rand[live] < a.ripples]
                    flat = math.sin(math.radians(a.pitch))
                    for i in sel.tolist():
                        k = age[i] / 0.45
                        r = cam.s / 100.0 * (0.4 + 2.6 * k)
                        base_px = over[min(max(int(gy[i]), 0), Ht - 1), min(max(int(gx[i]), 0), W - 1)].astype(float)
                        cc = base_px + (col[i][::-1] - base_px) * (1 - k)
                        cv2.ellipse(over, (int(gx[i] * 16), int(gy[i] * 16)), (int(r * 16), int(r * flat * 16)), 0, 0, 360,
                                    tuple(int(v) for v in cc), max(1, int(self.S)), cv2.LINE_AA, 4)
                    part = img[y0:y1, x0:x1].astype(np.float32)
                    img[y0:y1, x0:x1] = (part + (over[y0:y1, x0:x1] - part) * sc["mask"]).astype(np.uint8)
        # ---- trails
        if a.trail > 0:
            under = img.copy()
            for k in range(a.trail, 0, -1):
                j = max(fi - 2 * k, 0)
                tx, ty, tz = cam.px(self.pos[j].astype(np.float64))
                f = 0.55 * (1 - k / (a.trail + 1))
                xi = np.clip(tx.astype(int), 0, W - 1); yi = np.clip(ty.astype(int), 0, Ht - 1)
                bgc = under[yi, xi].astype(np.float32)
                C = (bgc + (col[:, ::-1] - bgc) * f).astype(np.int32).tolist()
                rr = cam.s * R_VIS * a.ball_size / tz * (1 - 0.6 * k / (a.trail + 1))
                moved = np.abs(self.pos[j][:, 1] - P[:, 1]) > 0.15
                for i in np.nonzero(moved)[0].tolist():
                    cv2.circle(img, (int(tx[i] * 16), int(ty[i] * 16)), int(max(rr[i], 0.7) * 16), tuple(C[i]), -1, cv2.LINE_AA, 4)
        # ---- mesh lines between neighbouring balls
        if a.mesh > 0:
            px, py, _ = cam.px(P)
            pts = np.c_[px, py] * 16
            over = img.copy()
            lc = bgr_t(rgb(a.mesh_color)) if a.mesh_color else bgr_t(self.glow_rgb)
            idx = np.arange(N)
            for nb in (sh.nR, sh.nD):
                m = nb != idx
                segs = np.stack([pts[idx[m]], pts[nb[m]]], 1).astype(np.int32)
                cv2.polylines(over, list(segs), False, lc, max(1, int(self.S)), cv2.LINE_AA, 4)
            cv2.addWeighted(over, a.mesh, img, 1 - a.mesh, 0, img)
        # ---- balls
        self.draw_balls(img, P, cam, col, fi, t)
        # ---- bloom
        out = img.astype(np.float32)
        if a.bloom > 0:
            sm = cv2.resize(img, (W // 4, Ht // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
            src = np.clip(sm - 95, 0, 255) * 1.7
            if self.light_scene:                                  # only the balls may glow on bright looks
                still = cv2.resize(sc["img"], (W // 4, Ht // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
                src = np.clip(src - np.clip(still - 95, 0, 255) * 1.7, 0, 255)
            bl1 = cv2.GaussianBlur(src, (0, 0), 2.5)
            bl2 = cv2.GaussianBlur(src, (0, 0), 9.0)
            bloom = cv2.resize(bl1 * 0.55 + bl2 * 0.9, (W, Ht), interpolation=cv2.INTER_LINEAR)
            if a.bloom != 1.0:
                bloom *= a.bloom
            out = np.clip(out + bloom, 0, 255)
        out = out * self.vig
        # ---- colour grade
        if a.saturation != 1.0:
            grey = out @ np.array([0.114, 0.587, 0.299], np.float32)
            out = grey[..., None] + (out - grey[..., None]) * a.saturation
        if a.contrast != 1.0:
            out = (out - 128) * a.contrast + 128
        if a.brightness != 1.0:
            out = out * a.brightness
        out = np.clip(out, 0, 255)
        self.overlay_text(out, t)
        # ---- fades
        k = 1.0
        if a.fade_in > 0:
            k = min(k, t / a.fade_in)
        if a.fade_out > 0:
            k = min(k, (a.duration - t - 1.0 / a.fps) / a.fade_out)
        if k < 1.0:
            out = out * max(k, 0.0)
        return out.astype(np.uint8)

    # ------------------------------------------------------------------
    def text_block(self, text, size, color, cy, cx=None, alpha=1.0):
        """render one line of text -> (x, y, premultiplied BGR, alpha)"""
        W, H_ = self.W, self.Ht
        size = max(8, int(size))
        try:
            from PIL import Image, ImageDraw, ImageFont
            font = None
            for f in [self.a.font, "DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf"]:
                if not f:
                    continue
                try:
                    font = ImageFont.truetype(f, size)
                    break
                except OSError:
                    if f == self.a.font:
                        sys.exit(f"could not load --font {f}")
            if font is None:
                font = ImageFont.load_default(size)
            box = font.getbbox(text)
            if box[2] - box[0] > W * 0.94 and size > 9:
                return self.text_block(text, size * W * 0.93 / (box[2] - box[0]), color, cy, cx, alpha)
            im = Image.new("L", (int(box[2] - box[0]) + 8, int(box[3] - box[1]) + 8), 0)
            ImageDraw.Draw(im).text((4 - box[0], 4 - box[1]), text, font=font, fill=255)
            m = np.asarray(im, np.float32) / 255.0
        except ImportError:
            sc = size / 30.0
            (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, sc, max(1, int(sc * 2)))
            m = np.zeros((th + bl + 8, tw + 8), np.uint8)
            cv2.putText(m, text, (4, th + 4), cv2.FONT_HERSHEY_DUPLEX, sc, 255, max(1, int(sc * 2)), cv2.LINE_AA)
            m = m.astype(np.float32) / 255.0
        shadow = cv2.GaussianBlur(np.pad(m, 6), (0, 0), 3.0) * 0.55
        m = np.pad(m, 6)
        col = rgb(color)[::-1]
        if col.mean() < 90:
            shadow *= 0.0
        al = np.clip(m + shadow * (1 - m), 0, 1) * alpha
        pm = (m * alpha)[..., None] * col
        h, w = al.shape
        x = int((W / 2 if cx is None else cx) - w / 2)
        x = min(max(x, 0), max(W - w, 0))
        y = min(max(int(cy - h / 2), 0), max(H_ - h, 0))
        return (x, y, pm[:H_, :W], al[:H_, :W, None])

    def make_text(self):
        a, W, H_, S = self.a, self.W, self.Ht, min(self.W, self.Ht) / 720.0
        items = []
        if a.title:
            items.append(self.text_block(a.title, 46 * S * a.text_size, a.text_color, H_ * 0.065))
        if a.subtitle:
            items.append(self.text_block(a.subtitle, 27 * S * a.text_size, a.text_color, H_ * 0.065 + 52 * S * a.text_size, alpha=0.8))
        if a.caption:
            items.append(self.text_block(a.caption, 32 * S * a.text_size, a.text_color, H_ * 0.92))
        if a.watermark:
            items.append(self.text_block(a.watermark, 22 * S, a.text_color, H_ - 26 * S, cx=W, alpha=0.6))
        self.counter_cache = {}
        return items

    def overlay_text(self, out, t):
        a = self.a
        items = list(self.text_layer)
        if a.counter:
            n = int(np.searchsorted(self.wave_t, t, side="right"))
            if n not in self.counter_cache:
                S = min(self.W, self.Ht) / 720.0
                self.counter_cache[n] = self.text_block(f"{a.counter_label} {n}".strip(), 34 * S * a.text_size,
                                                        a.text_color, self.Ht * (0.86 if a.caption else 0.93))
            items.append(self.counter_cache[n])
        for x, y, pm, al in items:
            h, w = al.shape[:2]
            roi = out[y:y + h, x:x + w]
            roi *= 1 - al[:roi.shape[0], :roi.shape[1]]
            roi += pm[:roi.shape[0], :roi.shape[1]]
        if a.progress_bar:
            h = max(3, int(self.Ht * 0.006))
            w = int(self.W * min((t + 1.0 / a.fps) / a.duration, 1.0))
            out[-h:, :w] = self.glow_rgb[::-1]


# =============================================================================
# 9.  SETTINGS  (priority: command line  >  --config file  >  --auto  >  --theme  >  defaults)
# =============================================================================
SIZES = {"reels": "720x1280", "shorts": "720x1280", "tiktok": "720x1280", "1080p": "1080x1920", "4k": "2160x3840",
         "square": "1080x1080", "portrait": "1080x1350", "landscape": "1280x720", "youtube": "1920x1080"}


def seconds(s):
    """15, 15s, 90, 1m30s, 2m, 1:30"""
    t = str(s).strip().lower()
    try:
        if ":" in t:
            m, sec = t.split(":")
            v = int(m) * 60 + float(sec)
        elif "m" in t:
            m, sec = t.split("m")
            v = float(m) * 60 + float(sec.rstrip("s") or 0)
        else:
            v = float(t.rstrip("s"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"bad time '{s}' (try 15, 30s, 1m30s or 1:30)")
    if v < 0:
        raise argparse.ArgumentTypeError("time can't be negative")
    return v


def build_parser():
    ap = argparse.ArgumentParser(description="Satisfying bouncing-ball sheet video renderer",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = None

    def group(title):
        nonlocal g
        g = ap.add_argument_group(title)

    def add(*n, **k):
        g.add_argument(*n, **k)

    group("easy start")
    add("--theme", default="classic", choices=list(THEMES), help="ready-made look + sounds (you can still override anything)")
    add("--config", default=None, help="JSON file with any of these settings")
    add("--save-config", default=None, help="write all current settings to a JSON file, then exit")
    add("--auto", default=None, help="random-but-reproducible look + sound from this seed string (daily jobs)")
    add("--preview", action="store_true", help="fast low-res draft (360p wide, 30 fps)")
    add("--list", "--list-shapes", dest="list", action="store_true", help="list every shape, theme, palette, sound ...")

    group("video")
    add("--duration", "--length", "--time", type=seconds, default=15.0, help="video length: 15, 30s, 1m30s, 1:30")
    add("--fps", type=int, default=60)
    add("--size", default="720x1280", help="WIDTHxHEIGHT or " + "/".join(SIZES))
    add("--landscape", action="store_true")
    add("--out", default=None)
    add("--crf", type=int, default=18, help="quality, lower = better (bigger file)")
    add("--still", type=seconds, default=None, help="only write a PNG of the frame at this time")
    add("--workers", type=int, default=1, help="CPU cores used for rendering (0 = all)")
    add("--fade-in", type=seconds, default=0.0)
    add("--fade-out", type=seconds, default=0.0)

    group("sheet shape")
    add("--shape", default="square")
    add("--width", type=float, default=1.0)
    add("--height", type=float, default=1.0)
    add("--polygon", default=None, help='custom outline: "x,y x,y x,y ..."')
    add("--particles", type=int, default=1089, help="number of balls (approx.)")
    add("--lattice", default="auto", choices=LATTICES, help="ball layout")

    group("balls")
    add("--ball-style", default="glow", choices=[s for s in STYLES if s != "image"])
    add("--ball-shape", default="circle", choices=BALL_SHAPES)
    add("--ball-size", type=float, default=1.0)
    add("--ball-spin", type=float, default=0.0, help="degrees/s (non-round shapes)")
    add("--ball-image", default=None, help="use your own PNG as the ball")
    add("--image-tint", type=float, default=0.0, help="0..1 colour your PNG with the palette")
    add("--squash", type=float, default=0.0, help="0..1 cartoon squash on landing (looks only)")
    add("--shading", type=float, default=0.48, help="0 = flat colour, 1 = strong lighting")
    add("--light-angle", type=float, default=None)

    group("ball colours")
    add("--palette", default="violet", choices=ALL_PALETTES)
    add("--ball-colors", default=None, help='your own gradient, centre to edge: "#ff0000,#ffff00,#00ffff"')
    add("--color-by", default="radius", choices=COLOR_BY)
    add("--color-repeat", type=float, default=4.0, help="number of bands / spiral turns")
    add("--color-image", default=None, help="paint a picture across the balls")
    add("--reverse-colors", action="store_true")
    add("--color-flow", type=float, default=0.0, help="colours travel along the gradient (try 0.3)")
    add("--hue-speed", type=float, default=0.0, help="rainbow shift, degrees/s (try 40)")
    add("--hit-flash", type=float, default=0.0, help="0..1 flash when a ball lands")
    add("--hit-color", default="white")

    group("effects")
    add("--bloom", type=float, default=1.0, help="glow around bright things (0 = off)")
    add("--floor-glow", type=float, default=1.0)
    add("--floor-glow-color", default=None)
    add("--shadow", type=float, default=1.0)
    add("--reflection", type=float, default=0.0, help="0..1 mirror floor")
    add("--ripples", type=float, default=0.0, help="0..1 fraction of landings that make a ring (try 0.1)")
    add("--trail", type=int, default=0, help="motion trail length (try 4)")
    add("--mesh", type=float, default=0.0, help="0..1 lines joining neighbouring balls")
    add("--mesh-color", default=None)

    group("base")
    add("--base", default="match", choices=ALL_BASES)
    add("--no-base", action="store_true")
    add("--base-design", default="grid", choices=ALL_DESIGNS)
    add("--base-color", default=None)
    add("--base-line-color", default=None)
    add("--base-line-color2", default=None, help="major grid lines / highlights")
    add("--base-side-color", default=None)
    add("--base-rim-color", default=None)
    add("--base-image", default=None, help="picture on top of the base")
    add("--base-thickness", type=float, default=3.2)
    add("--base-margin", type=float, default=1.14, help="base size around the sheet")
    add("--grid-spacing", type=float, default=1.0, help="size of the base pattern")
    add("--rim", type=float, default=1.0, help="edge line thickness (0 = off)")

    group("background")
    add("--bg-style", default="gradient", choices=BG_STYLES)
    add("--bg-top", "--bg-color", default=None)
    add("--bg-bottom", default=None)
    add("--bg-image", default=None)
    add("--bg-dim", type=float, default=0.7, help="brightness of --bg-image")
    add("--bg-blur", type=float, default=0.0)
    add("--glow-bg", type=float, default=1.0, help="soft light behind the sheet")
    add("--bg-glow-color", default=None)
    add("--vignette", type=float, default=1.0)
    add("--grain", type=float, default=1.1)
    add("--saturation", type=float, default=1.0)
    add("--contrast", type=float, default=1.0)
    add("--brightness", type=float, default=1.0)

    group("text")
    add("--title", default=None)
    add("--subtitle", default=None)
    add("--caption", default=None)
    add("--watermark", default=None)
    add("--counter", action="store_true", help="show the bounce count")
    add("--counter-label", default="BOUNCE")
    add("--progress-bar", action="store_true")
    add("--text-color", default="white")
    add("--text-size", type=float, default=1.0)
    add("--font", default=None, help="path to a .ttf")

    group("camera")
    add("--yaw", type=float, default=None)
    add("--pitch", type=float, default=28.0, help="6 = side view ... 89 = top view")
    add("--distance", type=float, default=128.0, help="smaller = stronger perspective")
    add("--zoom", type=float, default=1.0)
    add("--zoom-end", type=float, default=None, help="slow zoom towards this value")
    add("--orbit", type=float, default=0.0, help="camera turns, degrees/s (slower render)")
    add("--margin", type=float, default=None, help="empty border, fraction of width")

    group("sound")
    add("--sounds", default="rubber,glass,wood,marimba,water", help="comma list, or 'all'")
    add("--sound-mode", default="cycle", choices=SOUND_MODES,
        help="cycle = change material every few bounces; mix = random per hit; ball = each ball owns one; "
             "rings/sectors = by position; classic = your old thump")
    add("--sound-every", type=int, default=2, help="cycle mode: bounces before the material changes")
    add("--sample", default=None, help="your own sound file(s), comma separated (wav/mp3/...)")
    add("--scale", default="pentatonic", choices=list(SCALES))
    add("--note", default="C4", help="lowest note (C4, A3, F#2 or Hz)")
    add("--octaves", type=int, default=2)
    add("--pitch-by", default="radius", choices=PITCH_BY)
    add("--ring", type=float, default=1.0, help="how long sounds ring (0.5 short ... 2 long)")
    add("--sound-density", type=float, default=1.0, help="0..1 fraction of balls that make sound")
    add("--jitter", type=float, default=8.0, help="ms of natural spread between balls")
    add("--stereo", type=float, default=0.8)
    add("--reverb", type=float, default=0.16)
    add("--reverb-size", type=float, default=1.0)
    add("--thump", type=float, default=0.35, help="deep whump under each wave (0 = off)")
    add("--volume", type=float, default=1.0)
    add("--music", default=None, help="background music file (loops)")
    add("--music-volume", type=float, default=0.25)
    add("--no-audio", action="store_true")
    add("--audio-only", action="store_true", help="just write the .wav (quick way to try sounds)")
    add("--sound-demo", default=None, metavar="FILE.wav", help="hear every material, then exit")

    group("physics (the defaults are the current feel)")
    add("--physics", default="bounce", choices=["bounce", "cloth"])
    add("--bounce-period", type=float, default=1.6, help="seconds per bounce")
    add("--bounce-height", type=float, default=26.0)
    add("--ramp", type=seconds, default=None, help="time for the pattern to fully develop (default = video length)")
    add("--lead", type=float, default=0.45, help="how far the centre gets ahead of the edge")
    add("--pull-start", type=float, default=0.45)
    add("--pull-end", type=float, default=1.65)
    return ap


def resolve_settings(argv=None):
    ap = build_parser()
    defaults = vars(ap.parse_args([]))
    for act in ap._actions:
        act.default = argparse.SUPPRESS
    cli = vars(ap.parse_args(argv))
    conf = {}
    if cli.get("config"):
        import json
        with open(cli["config"], encoding="utf-8") as fh:
            conf = {k.replace("-", "_"): v for k, v in json.load(fh).items() if not k.startswith("_")}
    materials = conf.pop("materials", None)
    unknown = [k for k in conf if k not in defaults]
    if unknown:
        sys.exit(f"unknown setting(s) in config: {', '.join(unknown)}")
    for act in ap._actions:                      # validate config values like command-line ones
        v = conf.get(act.dest)
        if v is None:
            continue
        if act.type is not None:
            conf[act.dest] = act.type(v)
        if act.choices and conf[act.dest] not in act.choices:
            sys.exit(f"config: {act.dest} must be one of {', '.join(map(str, act.choices))}")
    auto = {}
    seed = cli.get("auto") or conf.get("auto")
    if seed:
        rnd = random.Random(seed)
        auto["theme"] = rnd.choice(list(THEMES))
        auto["shape"] = rnd.choice(sorted(SHAPES))
        auto["width"], auto["height"] = rnd.choice([(1, 1), (1, 1), (1.4, 1), (1, 1.3), (1.8, 1)])
        auto["base"] = rnd.choice(BASE_SHAPES)
        auto["lattice"] = rnd.choice(["square", "polar", "square", "polar", "hex", "spiral"])
        if auto["theme"] == "classic":
            auto["palette"] = rnd.choice(ALL_PALETTES)
            auto["base_design"] = rnd.choice(ALL_DESIGNS)
            auto["ball_style"] = rnd.choice(["glow", "glow", "glossy", "3d", "marble", "pearl", "metal", "neon", "glass"])
            auto["sounds"] = ",".join(rnd.sample(list(MATERIALS), 4))
    theme = cli.get("theme") or conf.get("theme") or auto.get("theme") or "classic"
    merged = dict(defaults)
    for layer in (THEMES[theme], auto, conf, cli):
        merged.update(layer)
    merged["theme"] = theme
    a = argparse.Namespace(**merged)
    a.materials = materials
    a.sounds_given = any("sounds" in d for d in (cli, conf))
    if isinstance(a.sounds, list):
        a.sounds = ",".join(a.sounds)
    if a.landscape and "size" not in cli:
        a.size = "1280x720"
    a.size = SIZES.get(str(a.size).lower(), str(a.size))
    if a.preview:
        w, h = (int(v) for v in a.size.lower().split("x"))
        k = 360.0 / min(w, h)
        if k < 1:
            a.size = f"{int(w * k)}x{int(h * k)}"
        a.fps = min(a.fps, 30)
        a.crf = max(a.crf, 25)
    if a.duration < 0.5 or a.fps < 1:
        sys.exit("--duration must be at least 0.5 s and --fps at least 1")
    a.particles = max(a.particles, 16)
    return a, defaults


def print_lists():
    for title, items in (("themes", THEMES), ("shapes", sorted(SHAPES)), ("ball styles", [s for s in STYLES if s != "image"]),
                         ("ball shapes", BALL_SHAPES), ("palettes", ALL_PALETTES), ("colour-by", COLOR_BY),
                         ("colour names", NAMED), ("layouts", LATTICES), ("bases", ALL_BASES), ("base designs", ALL_DESIGNS),
                         ("backgrounds", BG_STYLES), ("sounds", MATERIALS), ("sound modes", SOUND_MODES),
                         ("pitch-by", PITCH_BY), ("scales", SCALES), ("sizes", SIZES)):
        print(f"{title:13s}: {', '.join(items)}")


# =============================================================================
# 10. MAIN
# =============================================================================
_WORKER = None


def _init_worker(renderer, bounce_height):
    global _WORKER, BOUNCE_HEIGHT
    _WORKER, BOUNCE_HEIGHT = renderer, bounce_height        # Windows/macOS workers start fresh
    cv2.setNumThreads(1)


def _render_worker(fi):
    return _WORKER.frame(fi).tobytes()


def frames_bytes(rn, n, workers):
    if workers <= 1:
        for i in range(n):
            yield rn.frame(i).tobytes()
        return
    import multiprocessing as mp
    ctx = mp.get_context("spawn")             # "fork" can freeze once OpenCV has started its threads
    with ctx.Pool(workers, initializer=_init_worker, initargs=(rn, BOUNCE_HEIGHT)) as pool:
        for s in range(0, n, workers * 4):                       # small batches keep memory flat
            yield from pool.map(_render_worker, range(s, min(s + workers * 4, n)), chunksize=1)


def main():
    a, defaults = resolve_settings()
    if a.list:
        print_lists()
        return
    if a.save_config:
        import json
        skip = {"config", "save_config", "list", "sounds_given", "materials", "sound_demo"}
        with open(a.save_config, "w", encoding="utf-8") as fh:
            json.dump({k: v for k, v in vars(a).items() if k not in skip}, fh, indent=2)
        print("wrote", a.save_config)
        return
    if not shutil.which("ffmpeg") and a.still is None:
        sys.exit("ffmpeg not found - install it and make sure it is on PATH")
    if a.sound_demo:
        sound_demo(a.sound_demo, a)
        print("wrote", a.sound_demo)
        return
    if a.auto:
        print(f"auto look: theme={a.theme} shape={a.shape} {a.width}x{a.height} base={a.base}/{a.base_design} "
              f"palette={a.palette} sounds={a.sounds}")
    W, H_ = (int(v) for v in a.size.lower().split("x"))
    W, H_ = W // 2 * 2, H_ // 2 * 2
    if a.polygon:
        pts = np.array([[float(v) for v in p.split(",")] for p in a.polygon.split()], float)
        contours = [pts]
        name = "custom"
    else:
        if a.shape not in SHAPES:
            sys.exit(f"unknown shape '{a.shape}'. try --list")
        contours = SHAPES[a.shape](a.width, a.height)
        name = a.shape
    contours = [c * np.array([1.0, -1.0]) for c in contours]    # +z points at the camera -> flip so shapes appear upright
    if a.yaw is None:
        a.yaw = 45.0 if name in FOURFOLD else 20.0
    out = a.out or f"bounce_{name}_{a.base}_{a.base_design}.mp4"
    log = print
    t0 = time.time()
    if a.sound_mode != "classic" and not a.no_audio:
        sound_bank_setup(a)                       # fail early on a bad sound name / file
    log(f"[1/4] building sheet '{name}'")
    global FALL_TIME, G, BOUNCE_HEIGHT, LEAD_MAX, RA0, RA1
    FALL_TIME = a.bounce_period / 2.0
    BOUNCE_HEIGHT, LEAD_MAX, RA0, RA1 = a.bounce_height, a.lead, a.pull_start, a.pull_end
    G = 2.0 * BOUNCE_HEIGHT / FALL_TIME ** 2
    if a.lattice == "auto":
        a.lattice = "polar" if name in POLAR_SHAPES else "square"
    if a.physics == "cloth" and a.lattice in ("hex", "spiral"):
        log("  cloth physics needs a square or polar layout -> using square")
        a.lattice = "square"
    sheet = Sheet(contours, a.particles, a.lattice)
    log(f"  {sheet.N} balls")
    log("[2/4] simulating physics")
    ramp = a.ramp or a.duration
    if a.physics == 'bounce':
        pos, impacts = simulate_radial(sheet, a.duration, a.fps, log=log, ramp=ramp)
        hits = radial_hits(sheet, a.duration, ramp)
    else:
        pos, impacts = simulate(sheet, a.duration, a.fps, log=log)
        hits = hits_from_positions(pos, a.fps)

    tmp = tempfile.mkdtemp()
    wav = os.path.join(tmp, "a.wav")
    if a.audio_only:
        wav = out.rsplit(".", 1)[0] + ".wav"
    have_audio = False
    if not a.no_audio and a.still is None:
        if a.sound_mode == "classic":
            ne = make_audio(wav, a.duration, impacts)
            log(f"  audio: {ne} impacts (classic)")
        else:
            ne, names = make_ball_audio(wav, a.duration, sheet, hits, a)
            log(f"  audio: {ne} ball landings, {a.sound_mode} of {', '.join(names)}")
        have_audio = True
    if a.audio_only:
        log("wrote", wav)
        shutil.rmtree(tmp, ignore_errors=True)
        return

    log("[3/4] preparing renderer")
    rn = Renderer(sheet, pos, W, H_, a, hits)
    if a.still is not None:
        fi = min(int(a.still * a.fps), len(pos) - 1)
        png = out.rsplit(".", 1)[0] + f"_{a.still:.2f}s.png"
        cv2.imwrite(png, rn.frame(fi))
        log("wrote", png)
        shutil.rmtree(tmp, ignore_errors=True)
        return
    workers = a.workers or os.cpu_count() or 1
    log(f"[4/4] rendering {len(pos)} frames @ {W}x{H_} {a.fps}fps -> {out}")
    gop = max(int(round(a.fps * 2)), 1)
    ff = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H_}",
          "-r", str(a.fps), "-i", "-"]
    if have_audio:
        ff += ["-i", wav]
    ff += ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
           "-c:v", "libx264", "-preset", "medium", "-crf", str(a.crf),
           "-profile:v", "high", "-level:v", "4.2",
           "-pix_fmt", "yuv420p",
           "-fps_mode", "cfr", "-r", str(a.fps),
           "-video_track_timescale", "60000",
           "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0",
           "-maxrate", "8M", "-bufsize", "16M",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-movflags", "+faststart"]
    if have_audio:
        ff += ["-c:a", "aac", "-ar", str(SR), "-ac", "2", "-b:a", "192k", "-shortest"]
    ff += [out]
    pr = subprocess.Popen(ff, stdin=subprocess.PIPE)
    try:
        for i, data in enumerate(frames_bytes(rn, len(pos), workers)):
            pr.stdin.write(data)
            if i % (a.fps * 2) == 0:
                log(f"  frame {i}/{len(pos)}  ({time.time() - t0:.0f}s)")
    finally:
        pr.stdin.close()
        pr.wait()
    shutil.rmtree(tmp, ignore_errors=True)
    if pr.returncode:
        sys.exit("ffmpeg failed")
    log(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
