#!/usr/bin/env python3
"""
ASCII LILY BOUQUET
------------------
Grass shoots up, stems carry dark buds, the buds open into lilies,
and dust sparkles drift around. Everything is drawn as dense colour ASCII
characters in an OpenCV window (real 3D point-cloud + z-buffer underneath).

    pip install numpy opencv-python
    python lily_bouquet.py                 # live window  (q / Esc = quit, r = replay)
    python lily_bouquet.py --record out.mp4   # records one loop to a video file
"""
import argparse
import math
import sys
import time

import cv2
import numpy as np

# ------------------------------------------------------------------ settings
COLS, ROWS = 210, 150          # character grid  (window = COLS*CW x ROWS*CH pixels)
CW, CH = 4, 7                  # pixel size of one character cell
FPS = 30
LOOP_SECONDS = 15              # replay the whole growth every N seconds (0 = never)
TILT = 0.25                    # camera looks down by this angle
SWING = 0.55                   # how far the bouquet turns left/right (rad)
D = 16.0                       # camera distance
BOT = -1.7                     # y where stems/grass start
CEN = np.array([0.0, 1.15, 0.0])
ASPECT = CH / CW
SC = ROWS / 7.0                # rows per world unit
rng = np.random.default_rng(3)


# ------------------------------------------------------------------ glyph atlas (sorted by ink density)
def build_atlas():
    cand = "`.,-':;_~^\"!i+=*lI|/\\[]{}()<>?1tfjrxnuvczXYUJCLQ0OZmwqpdbkhao#MW&8%B@$"
    gl = []
    for ch in cand:
        big = np.zeros((28, 24), np.uint8)
        cv2.putText(big, ch, (2, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2, cv2.LINE_AA)
        g = cv2.resize(big, (CW, CH), interpolation=cv2.INTER_AREA).astype(np.float32)
        gl.append((g.mean(), g))
    gl.sort(key=lambda x: x[0])
    n = 28
    sel = [gl[int(i * (len(gl) - 1) / (n - 1))][1] for i in range(n)]
    atlas = np.zeros((n + 1 + 4, CH, CW), np.uint8)
    top = max(g.max() for g in sel)
    for i, g in enumerate(sel):
        atlas[i + 1] = np.clip(g * (255.0 / top) * 1.7, 0, 255)
    for j, ch in enumerate("-/|\\"):                      # direction glyphs for the stems
        big = np.zeros((28, 24), np.uint8)
        cv2.putText(big, ch, (2, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2, cv2.LINE_AA)
        g = cv2.resize(big, (CW, CH), interpolation=cv2.INTER_AREA).astype(np.float32)
        atlas[n + 1 + j] = np.clip(g * (255.0 / top) * 2.0, 0, 255)
    return atlas, n


ATLAS, NLEV = build_atlas()


# ------------------------------------------------------------------ helpers
def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def smooth(x):
    x = min(max(float(x), 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ss(x, a, b):
    y = np.clip((x - a) / (b - a), 0.0, 1.0)
    return y * y * (3 - 2 * y)


def bez(P, s):
    s = np.atleast_1d(s).astype(float)[:, None]
    q = 1 - s
    pt = q**3 * P[0] + 3 * q * q * s * P[1] + 3 * q * s * s * P[2] + s**3 * P[3]
    dv = 3 * q * q * (P[1] - P[0]) + 6 * q * s * (P[2] - P[1]) + 3 * s * s * (P[3] - P[2])
    return pt, dv


UPV = np.array([0.0, 1.0, 0.0])


class Obj:
    pass


# ------------------------------------------------------------------ lily design
# (edge/tip colour, mid colour, throat colour)
SCHEMES = [
    ((250, 130, 80), (205, 28, 42), (255, 205, 70)),     # red, orange tips
    ((250, 200, 230), (225, 60, 170), (250, 230, 120)),  # magenta, pale edges
    ((255, 248, 238), (250, 205, 170), (225, 230, 120)), # white / peach
    ((255, 238, 120), (245, 195, 40), (140, 170, 40)),   # yellow
    ((255, 195, 105), (240, 120, 40), (255, 220, 90)),   # orange
    ((255, 220, 238), (240, 120, 190), (255, 240, 150)), # pink
    ((225, 60, 70), (140, 10, 38), (245, 175, 55)),      # deep red
]
ORDER = [0, 1, 2, 3, 4, 5, 0, 6, 1, 3, 2]

HC = np.array([0.0, 2.3, 0.0])         # bouquet centre; lilies sit on a dome around it
HEADS = []
N0 = 20
for i in range(N0):
    yy = 1 - 2 * (i + 0.5) / N0
    if yy < -0.2:
        continue
    rr_ = math.sqrt(1 - yy * yy)
    th_ = i * 2.39996
    dv_ = np.array([rr_ * math.cos(th_), yy, rr_ * math.sin(th_)])
    HEADS.append(tuple(HC + dv_ * (1.55 + rng.uniform(-0.1, 0.15))))

SU = np.linspace(0, 1, 110)                      # stem samples
UN, VN = 40, 16                                  # tepal grid
_u, _v = np.meshgrid(np.linspace(0.04, 1, UN), np.linspace(-1, 1, VN))
TU, TV = _u.ravel(), _v.ravel()
TT = len(TU)
SHP = 3.0 * TU**0.55 * (1 - TU) ** 0.9           # lanceolate outline
_rho = lambda u: 0.30 * (0.25 + 0.75 * np.maximum(np.sin(np.pi * np.clip(u, 0, 1) ** 0.85), 0) ** 0.8)
RHO = _rho(TU)
DRHO = (_rho(TU + 1e-3) - _rho(TU - 1e-3)) / 2e-3 / 1.05

# leaf template
_lu, _lv = np.meshgrid(np.linspace(0.04, 1, 30), np.linspace(-1, 1, 7))
LU, LV = _lu.ravel(), _lv.ravel()
LHW = 0.10 * np.sin(np.pi * LU) ** 0.7
_lc = np.array([30.0, 110, 40])[None] * (1 - LU[:, None]) + np.array([115.0, 205, 85])[None] * LU[:, None]
LCOL = np.clip(_lc * (1 + 0.35 * (np.abs(LV) < 0.2)[:, None]), 0, 255)

# stamens + pistil template
FN = 14
_k = np.repeat(np.arange(7), FN)
FQ = np.tile(np.linspace(0.05, 1, FN), 7)
F_PSI = _k * (2 * math.pi / 6)
F_PIST = (_k == 6)
F_OUT = np.where(F_PIST, 0.04, 0.50)
F_UP = np.where(F_PIST, 0.55, 0.32)
ANT_K = np.repeat(np.arange(6), 8)
ANT_OFF = rng.normal(size=(48, 3)) * 0.05


def tepal_colors(U, V, inner, scheme, rnd):
    edge, mid, thr = [np.array(c, float) for c in scheme]
    t1 = ss(U, 0.06, 0.40)[:, None]
    t2 = ss(U, 0.50, 1.0)[:, None]
    c = thr * (1 - t1) + mid * t1
    c = c * (1 - t2) + edge * t2
    c = c * (1 - 0.28 * np.exp(-((V / 0.16) ** 2)))[:, None]      # darker centre vein
    spot = (rnd < 0.06) & (U > 0.12) & (U < 0.62) & (np.abs(V) < 0.75) & inner
    c[spot] = mid * 0.35                                          # freckles
    return c


def make_flowers():
    out = []
    n = len(HEADS)
    perm = rng.permutation(n)
    for i, (hx, hy, hz) in enumerate(HEADS):
        fl = Obj()
        scheme = SCHEMES[ORDER[i % len(ORDER)]]
        head = np.array([hx, hy, hz])
        f0 = unit(head - HC + np.array([0.0, 0.25, 0.0]))
        base = np.array([0.25 * hx, BOT, 0.25 * hz])
        Hh = hy - base[1]
        fl.P = np.array([base, base + np.array([0, 0.45 * Hh, 0]), head - f0 * 0.3 * Hh, head])
        fl.R = rng.uniform(0.80, 0.95)

        roll = rng.uniform(0, 6.28)
        cols, parts = [], {k: [] for k in ("U", "V", "PHI", "INNER", "HW", "BO", "BT", "RK", "RND")}
        for k in range(6):
            inner = bool(k % 2)
            rnd = rng.random(TT)
            parts["U"].append(TU)
            parts["V"].append(TV)
            parts["PHI"].append(np.full(TT, roll + k * math.pi / 3))
            parts["INNER"].append(np.full(TT, inner))
            parts["HW"].append((0.25 if inner else 0.18) * SHP)
            parts["BO"].append(np.full(TT, (0.55 if inner else 0.35) + rng.uniform(-0.05, 0.1)))
            parts["BT"].append(np.full(TT, -0.35 if inner else -0.50))
            parts["RK"].append(np.full(TT, 0.93 if inner else 1.0))
            parts["RND"].append(rnd)
            cols.append(tepal_colors(TU, TV, np.full(TT, inner), scheme, rnd))
        for key, vals in parts.items():
            setattr(fl, key, np.concatenate(vals))
        fl.COL = np.concatenate(cols)
        fl.cphi, fl.sphi = np.cos(fl.PHI), np.sin(fl.PHI)
        fl.BETA = fl.BO + (fl.BT - fl.BO) * fl.U ** 1.3
        fl.cb, fl.sb = np.cos(fl.BETA), np.sin(fl.BETA)
        fl.THB = fl.PHI + fl.V * (math.pi / 6) * 1.15
        fl.cth, fl.sth = np.cos(fl.THB), np.sin(fl.THB)
        fl.AO = (0.55 + 0.45 * ss(fl.U, 0.05, 0.5)) * (1 - 0.25 * np.exp(-((fl.V / 0.16) ** 2)))
        fl.RHO = np.tile(RHO, 6)
        fl.DRHO = np.tile(DRHO, 6)
        mid = np.array(scheme[1], float)
        bud = 0.55 * mid + 0.45 * np.array([105.0, 115, 45])
        fl.BUDCOL = bud[None] * (0.7 + 0.4 * fl.U)[:, None]
        # stamens
        roll2 = rng.uniform(0, 6.28)
        fl.fpsi = F_PSI + roll2
        fl.fc, fl.fs = np.cos(fl.fpsi), np.sin(fl.fpsi)
        fl.leaves = [(rng.uniform(0.30, 0.45), rng.uniform(0, 6.28), rng.uniform(1.0, 1.5)),
                     (rng.uniform(0.50, 0.62), rng.uniform(0, 6.28), rng.uniform(0.9, 1.4)),
                     (rng.uniform(0.66, 0.80), rng.uniform(0, 6.28), rng.uniform(0.8, 1.2))]
        fl.t0 = 1.0 + 0.2 * perm[i]
        fl.ph = rng.uniform(0, 6.28)
        out.append(fl)
    return out


def make_blades():
    out = []
    for j in range(50):
        b = Obj()
        wide = j >= 40
        al = rng.uniform(0, 2 * math.pi)
        c, s = math.cos(al), math.sin(al)
        r0 = rng.uniform(0.05, 0.45)
        Ht = rng.uniform(0.7, 1.4) if wide else rng.uniform(1.5, 3.6)
        rt = rng.uniform(0.6, 1.7) if wide else rng.uniform(0.1, 1.5)
        base = np.array([r0 * c, BOT, r0 * s])
        tipy = BOT + Ht * (0.55 if wide else 1.0)
        b.P = np.array([base,
                        base + np.array([0, 0.55 * Ht, 0]),
                        np.array([rt * 0.55 * c, BOT + Ht * (1.05 if wide else 0.8), rt * 0.55 * s]),
                        np.array([rt * c, tipy, rt * s])])
        b.side = np.array([-s, 0.0, c])
        b.M = 90
        b.u = np.linspace(0, 1, b.M)
        b.v = np.linspace(-1, 1, 13 if wide else 3)
        b.hw = 0.20 if wide else 0.04
        w = np.sin(np.pi * b.u**0.85) ** 0.7
        b.wprof = w
        t = np.repeat(b.u, len(b.v))
        vv = np.tile(b.v, b.M)
        base_c = np.array([20.0, 95, 35])[None] * (1 - t[:, None]) + np.array([115.0, 230, 90])[None] * t[:, None]
        b.COL = np.clip(base_c * (1 + 0.3 * (np.abs(vv) < 0.2)[:, None]), 0, 255)
        b.t0 = rng.uniform(0.05, 1.3)
        b.dur = rng.uniform(1.6, 2.4)
        b.ph = rng.uniform(0, 6.28)
        out.append(b)
    return out


FLOWERS = make_flowers()
BLADES = make_blades()

NSP = 150
SP_X = rng.uniform(-3.2, 3.2, NSP)
SP_Z = rng.uniform(-2.2, 2.2, NSP)
SP_Y = rng.uniform(0, 8.0, NSP)
SP_PH = rng.uniform(0, 6.28, NSP)
SP_W = rng.uniform(1.0, 3.0, NSP)


# ------------------------------------------------------------------ scene at time t
# piece = (points, normals, colours(n,3) or (3,), two_sided, fixed_mode, ao)
#   fixed_mode: -1 normal shading, -2 stem (draw / | \ - by direction), -3 sparkle (ao = brightness)
def scene(t):
    pcs = []

    for b in BLADES:
        x = (t - b.t0) / b.dur
        if x <= 0:
            continue
        g = 1 - (1 - min(x, 1.0)) ** 2.2
        P = b.P.copy()
        P[3] += 0.07 * g * np.array([math.sin(0.8 * t + b.ph), 0, math.cos(0.6 * t + b.ph)])
        pt, dv = bez(P, b.u * g)
        tg = unit(dv)
        wid = b.hw * b.wprof * (0.35 + 0.65 * g)
        pos = (pt[:, None, :] + b.side * (wid[:, None, None] * b.v[None, :, None])).reshape(-1, 3)
        nrm = np.repeat(unit(np.cross(tg, b.side)), len(b.v), axis=0)
        pcs.append((pos, nrm, b.COL, True, -1, 0.9))

    for fl in FLOWERS:
        x = (t - fl.t0) / 2.2
        if x <= 0:
            continue
        g = 1 - (1 - min(x, 1.0)) ** 2.5
        kb = (t - fl.t0 - 1.5) / 1.8
        s = smooth(kb)
        sw = 0.09 * g * np.array([math.sin(0.9 * t + fl.ph), 0.0, math.cos(0.7 * t + 1.7 * fl.ph)])
        P = fl.P.copy()
        P[2] += 0.5 * sw
        P[3] += sw

        # stem
        pt, dv = bez(P, SU * g)
        tg = unit(dv)
        pcs.append((pt, tg, np.array([55.0, 165, 70]), True, -2, 1.0))
        tip, f = pt[-1], tg[-1]

        # leaves
        for sl, al, L in fl.leaves:
            ls = smooth((g - sl) / 0.3)
            if ls <= 0:
                continue
            bp = bez(P, sl)[0][0]
            d = unit(np.array([math.cos(al), 0.6, math.sin(al)]))
            sd = unit(np.cross(UPV, d))
            ll = LU * L * ls
            pos = bp + d * ll[:, None] + sd * (LV * LHW * L * ls)[:, None] - UPV * (0.35 * ll * ll)[:, None]
            nrm = np.tile(unit(np.cross(d, sd)), (len(LU), 1))
            pcs.append((pos, nrm, LCOL, True, -1, 0.9))

        # lily head: slender bud  ->  morph  ->  open star with recurved tepals
        sg = smooth(g * 8)
        R = fl.R * sg
        ref = UPV if abs(f[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        a = unit(np.cross(f, ref))
        b_ = np.cross(f, a)

        if s < 1.0:
            Rb = R * 0.62
            rad = a * fl.cth[:, None] + b_ * fl.sth[:, None]
            pos_b = tip + f * (Rb * 1.05 * fl.U)[:, None] + rad * (Rb * fl.RHO)[:, None]
            nrm_b = unit(rad - f * fl.DRHO[:, None])
        if s > 0.0:
            Rk = R * fl.RK
            rr = Rk * (0.05 + 0.95 * fl.U)
            d = fl.cphi[:, None] * a + fl.sphi[:, None] * b_
            sd = -fl.sphi[:, None] * a + fl.cphi[:, None] * b_
            nn = f * fl.cb[:, None] - d * fl.sb[:, None]
            lat = fl.V * fl.HW * Rk * (1 + 0.12 * np.sin(9 * np.pi * fl.U) * np.abs(fl.V))
            pos_o = (tip + d * (rr * fl.cb)[:, None] + f * (rr * fl.sb)[:, None] + sd * lat[:, None]
                     + nn * (0.28 * fl.V * fl.V * fl.HW * Rk)[:, None])
            nrm_o = unit(nn + sd * (fl.V * 0.35)[:, None])
        if s <= 0.0:
            pos, nrm = pos_b, nrm_b
        elif s >= 1.0:
            pos, nrm = pos_o, nrm_o
        else:
            pos = pos_b * (1 - s) + pos_o * s
            nrm = unit(nrm_b * (1 - s) + nrm_o * s)
        cs = smooth((kb - 0.05) / 0.5)
        col = fl.BUDCOL * (1 - cs) + fl.COL * cs if cs < 1.0 else fl.COL
        pcs.append((pos, nrm, col, True, -1, fl.AO))

        # stamens + pistil
        if s > 0.3:
            Ro = R * smooth((s - 0.3) / 0.7)
            dirv = a * fl.fc[:, None] + b_ * fl.fs[:, None]
            out_ = (F_OUT * Ro * FQ ** 1.2)[:, None]
            up_ = (F_UP * Ro * (FQ - 0.35 * FQ * FQ))[:, None]
            fpos = tip + dirv * out_ + f * up_
            fcol = np.where(F_PIST[:, None], np.array([235.0, 240, 150]), np.array([205.0, 225, 130]))
            pcs.append((fpos, np.tile(f, (len(fpos), 1)), fcol, True, -1, 1.0))
            ends = fpos.reshape(7, FN, 3)[:6, -1, :]
            apos = ends[ANT_K] + ANT_OFF * Ro
            pcs.append((apos, np.tile(f, (len(apos), 1)), np.array([185.0, 85, 28]), True, -1, 1.0))

    # drifting dust
    if t > 2.0:
        fade = smooth((t - 2.0) / 2.0)
        sy = BOT + ((SP_Y + 0.35 * t) % 8.0)
        sx = SP_X + 0.15 * np.sin(0.7 * t + SP_PH)
        tw = 0.5 + 0.5 * np.sin(SP_W * t + SP_PH)
        m = tw > 0.45
        pos = np.stack([sx, sy, SP_Z], 1)[m]
        br = (0.15 + 0.5 * tw[m]) * fade
        pcs.append((pos, np.tile(UPV, (len(pos), 1)), np.array([255.0, 238, 205]), True, -3, br))

    # Avoid concatenating an empty list before the animation starts.
    if not pcs:
        return (
            np.empty((0, 3), dtype=np.float32),  # points
            np.empty((0, 3), dtype=np.float32),  # normals
            np.empty((0, 3), dtype=np.float32),  # colours
            np.empty(0, dtype=np.int32),         # effects
            np.empty(0, dtype=np.float32),       # brightness
        )

    cnt = [len(p[0]) for p in pcs]
    P = np.concatenate([p[0] for p in pcs])
    N = np.concatenate([p[1] for p in pcs])
    C = np.concatenate([np.broadcast_to(p[2], (n, 3)) for p, n in zip(pcs, cnt)])
    FX = np.repeat([p[4] for p in pcs], cnt)
    AO = np.concatenate([np.broadcast_to(p[5], (n,)) for p, n in zip(pcs, cnt)])
    return P, N, C, FX, AO


# ------------------------------------------------------------------ render
LIGHT = unit(np.array([-0.5, 0.7, -0.5]))


def draw(t):
    P, N, C, FX, AO = scene(t)

    ay = SWING * math.sin(0.32 * t) + 0.15
    ca, sa, cb, sb = math.cos(ay), math.sin(ay), math.cos(TILT), math.sin(TILT)
    Ry = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
    Rx = np.array([[1, 0, 0], [0, cb, sb], [0, -sb, cb]])
    M = Rx @ Ry
    Q = (P - CEN) @ M.T
    Nc = N @ M.T

    depth = D + Q[:, 2]
    k = SC * D / depth
    col = np.rint(COLS / 2.0 + ASPECT * k * Q[:, 0]).astype(np.int32)
    row = np.rint(ROWS / 2.0 - k * Q[:, 1]).astype(np.int32)
    ok = (col >= 0) & (col < COLS) & (row >= 0) & (row < ROWS) & (depth > 1)

    diff = np.abs(Nc @ LIGHT)
    b = (0.20 + 0.80 * diff ** 1.3) * AO * np.clip(1.05 - 0.05 * (depth - D), 0.7, 1.1)
    b = np.where(FX == -3, AO, b)
    b = np.clip(b, 0.0, 0.999)

    # stems: choose - / | \ from the on-screen direction
    ang = np.arctan2(Nc[:, 1], Nc[:, 0]) % np.pi
    stem_ch = np.where((ang < 0.39) | (ang > 2.75), 1,
                       np.where(ang < 1.18, 2, np.where(ang < 1.96, 3, 4)))

    lum = np.clip((C @ np.array([0.30, 0.59, 0.11])) / 255.0 * 1.15, 0, 1)
    lev = 1 + (((b * (0.45 + 0.55 * lum)) ** 0.7) * NLEV).astype(np.int32)
    lev = np.where(FX == -3, 1 + (b * 4).astype(np.int32), lev)
    rgb = np.clip(C * (0.38 + 0.95 * b)[:, None], 0, 255)

    chb = np.zeros(ROWS * COLS, np.int32)
    clb = np.zeros((ROWS * COLS, 3), np.uint8)
    sel = np.nonzero(ok)[0]
    if sel.size:
        cell = row[sel] * COLS + col[sel]
        d = depth[sel]
        key = cell + (d - d.min()) / (np.ptp(d) + 1e-9) * 0.999
        order = np.argsort(key)
        cs_ = cell[order]
        first = np.concatenate(([True], cs_[1:] != cs_[:-1]))      # nearest point per cell
        pick = sel[order[first]]
        chb[cell[order[first]]] = lev[pick]
        clb[cell[order[first]]] = rgb[pick].astype(np.uint8)
        st = FX[pick] == -2
        if st.any():
            chb[cell[order[first]][st]] = NLEV + stem_ch[pick][st]

    idx = chb.reshape(ROWS, COLS)
    mimg = ATLAS[idx].transpose(0, 2, 1, 3).reshape(ROWS * CH, COLS * CW)
    cimg = cv2.resize(clb.reshape(ROWS, COLS, 3)[:, :, ::-1], (COLS * CW, ROWS * CH),
                      interpolation=cv2.INTER_NEAREST)
    img = cv2.multiply(cimg, cv2.merge([mimg, mimg, mimg]), scale=1 / 255.0)

    # Boost saturation and brightness for richer petals and leaves.
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    sat = np.clip(sat.astype(np.float32) * 1.35 + 12, 0, 255).astype(np.uint8)
    val = np.clip(val.astype(np.float32) * 1.10 + 4, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(cv2.merge([hue, sat, val]), cv2.COLOR_HSV2BGR)

    # Give the empty space a subtle deep-violet tint.
    bg = np.zeros_like(img)
    bg[:, :, 0] = np.linspace(22, 8, img.shape[0], dtype=np.uint8)[:, None]
    bg[:, :, 1] = 3
    bg[:, :, 2] = np.linspace(12, 24, img.shape[0], dtype=np.uint8)[:, None]
    img = cv2.add(img, bg)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", metavar="FILE", help="write one loop to an mp4 file and exit")
    args = ap.parse_args()

    if args.record:
        dur = LOOP_SECONDS or 15
        vw = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (COLS * CW, ROWS * CH))
        n = int(dur * FPS)
        for i in range(n):
            vw.write(draw(i / FPS))
            if i % FPS == 0:
                print(f"\rrecording {i // FPS + 1}/{int(dur)} s", end="")
        vw.release()
        print("\nsaved", args.record)
        return

    cv2.namedWindow("ASCII Lily Bouquet", cv2.WINDOW_AUTOSIZE)
    t0 = time.perf_counter()
    while True:
        now = time.perf_counter()
        t = now - t0
        if LOOP_SECONDS:
            t %= LOOP_SECONDS
        cv2.imshow("ASCII Lily Bouquet", draw(t))
        wait = max(1, int(1000 / FPS - (time.perf_counter() - now) * 1000))
        key = cv2.waitKey(wait) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("r"):
            t0 = time.perf_counter()
        if cv2.getWindowProperty("ASCII Lily Bouquet", cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()