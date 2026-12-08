"""
02e_device_microct.py -- DEVICE PACKAGE from a microCT SEGMENTATION of a real self-expanding frame (EVOQUE 48 mm scan -> package of any IFU size 44/48/52/56).
Same interface as 02c (pattern.npz + skirt.npz + device.json) -> 02d meshes it unchanged; adds anchors.npz (02b reads it).
Method (every step is general; the search windows in DEV are device-specific and stated):
  1 points    stream the gzip NRRD slice by slice (low RAM) -> foreground voxel centres (mm) of the chosen component (z window)
  2 axis      N-fold rotational SELF-SIMILARITY: rotate a sample of metal points by +-360/N and +-720/N about a trial axis (centre + tilt),
              mean capped distance to the nearest metal point, only for rotated points inside the field of view -> Nelder-Mead
  3 phase     circular mean of N theta of the atrial-end points (paddles) -> paddles at natural angle 180/N, anchors at 0
  4 profiles  inner frame = ridge of the r-z density per z; outer frame = ridge along rays from a centre inside its arc + a short
              per-z ridge down to the paddle Y junction (both frames start at the Y); smoothing splines
  5 FOLD      every visible unit is mapped onto ONE unit (theta mod 360/N): per-unit chart occupancy (theta, s) of the metal within the
              strut shell, MAJORITY VOTE over the units that the field of view covers (= average of all visible units) -> Gaussian
              smoothing + threshold (= the smoothed MASK)
  6 graph     skeleton of the periodic (tiled x3) mask -> pixel graph -> spurs < SPUR mm pruned, junction pixels merged -> struts of the
              reference unit (edge midpoint inside it) replicated N times (exact symmetry); centre lines smoothed (splines)
  7 sizes     strut WIDTH: chord across the mask along the physical in-surface normal (median over the strut mid-span);
              THICKNESS per frame: local through-thickness spread of the metal (p2-p98, / 0.96 for a uniform section), median
  8 paddles   straight members (02d tip sweeps): Y junction -> paddle end, stem width; the knobs (delivery-catheter interface) are ignored
  9 anchors   centre line from the root on the inner frame to the tip; the flattened tip is cut (SIMPLIFIED) and a RIGID BALL is put at the
              end of MEASURED size (cfg.ANCHOR_BALL_D, same for all sizes; far side of the ball = measured tip); beams / skins / balls are written by 02b + 03
  9b arm section MEASURED: per anchor + station, metal within +-0.12 mm of the plane normal to the arm: t = extent in the bending (r-z) plane,
              b = circumferential width (robust p2-p98 / 0.96); medians -> anchors.npz arm_t / arm_b (package scale) -> EI = E b t^3 / 12
 10 size rule MEASURED on the 48 + 56 microCT (same scan, 2026-12-08): inner frame (lumen), paddles, strut sections (T, W), anchor arm
              section and HEIGHT are the same in every size (Edwards: 33 mm height, 28 mm valve for 44-56); only the outer frame + anchors
              move radially by delta = (size - size_scan)/2, ramped in over the first SIZE_RAMP mm of gap from the inner frame (fit on the
              visible 56 outer profile: RMS 0.72 mm vs 1.54 for a scaled gap). Balls keep their measured size.
              scan -> natural (atrium up) -> package (rot_deg 90, z_pkg = z0 - z_nat): z0 puts the room-skin widest band at the replica
              (STL) widest-band height, so package coordinates are comparable between devices
 11 skirt     SYNTHETIC (replica rule, Bressloff's paper PET): fabric mid-surface on the inner face of the outer struts + 1 mm room skin
QC (device.json + PNG/VTP): axis symmetry error, units visible per pixel, unit-to-unit agreement, metal points within 0.15 mm of the
reconstructed struts (and reverse), width / thickness distributions, volume reconstructed vs scanned, node estimate for 02d.
Usage: python 02e_device_microct.py --seg <Segmentation.seg.nrrd> [--z 0 36.5] [--out evoque_44_ct_lc] [--size_scan 48] [--size 44]
"""
import argparse
import importlib.util
import json
import re
import zlib
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator, UnivariateSpline
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

import fea_config as cfg
import fea_device as fd

# device-specific search windows (scan frame, mm; EVOQUE 48 lower stent) -- the only hand-set values, all reported in device.json
DEV = dict(N=9, inner_r=(13.3, 17.2), outer_centre=(19.5, 18.5), outer_rays_deg=(-116, 70), outer_rho=(2.0, 9.5),
           outer_zmax=27.8, anchor_r=24.25, anchor_z=21.0, paddle_r=15.0, shell=0.6, spur_mm=1.0, merge_mm=0.6,
           anchor_centre=(21.0, 26.0), y_z=7.0)           # y_z: height of the paddle Y junction (both frames start there)
SPLINE_S = 0.003          # smoothing of the profiles (mm^2 per point)
MASK_SIGMA = 1.5          # px: Gaussian smoothing of the majority fraction before thresholding (the smoothed mask)
HEX_ACROSS = 0.70 / 0.26  # elements across a strut width in the replica mesh that passed the air tests -> suggested 02d size h = W / HEX_ACROSS
JUNC_RATIO = 0.55 / 0.70  # junction disk radius / strut width in the replica mesh
SIZE_RAMP=4.0  # mm: size rule ramp (fit on the 56 outer profile); an INWARD move must stay < SIZE_RAMP so the outer frame never crosses the inner one

def size_map(r,z,Ci,delta,ramp=SIZE_RAMP):
    """MEASURED EVOQUE size rule (scan frame): radial move delta * clip(gap / ramp, 0, 1), gap = r - r_inner(z); z unchanged.
    gap 0 (inner frame, Y junction, anchor roots) -> no move; outer flare and anchor arms -> full delta."""
    r=np.asarray(r,float); g=r-np.interp(z, Ci[:, 1], Ci[:, 0])
    return r + delta*np.clip(g/ramp,0.0,1.0)

def remap_arc(s, sC, sC_new):
    """arc length on the old profile -> arc length on the mapped profile (same vertices); slope 1 beyond the ends"""
    s = np.asarray(s, float)
    return np.interp(s, sC, sC_new) + np.minimum(s, 0.0) + np.maximum(s - sC[-1], 0.0)

# ---------------------------------------------------------------- 1 points
def read_points(path, z_lo, z_hi):
    raw = Path(path).read_bytes(); i = raw.find(b"\n\n"); hdr = raw[:i].decode("latin1"); data = raw[i + 2:]
    nx, ny, nz = [int(v) for v in re.search(r"sizes: (.*)", hdr).group(1).split()]
    dirs = [[float(v) for v in t.split(",")] for t in re.findall(r"\(([^)]*)\)", re.search(r"space directions: (.*)", hdr).group(1))]
    sp = np.array([abs(dirs[k][k]) for k in range(3)]); assert "gzip" in hdr, "expects a gzip-encoded NRRD"
    d = zlib.decompressobj(16 + zlib.MAX_WBITS); pos, sl, CH, tail, pts = 0, nx * ny, 1 << 16, b"", []
    k_lo, k_hi = int(z_lo / sp[2]), int(np.ceil(z_hi / sp[2]))
    for k in range(min(nz, k_hi + 1)):
        chunks, got = [], 0
        while got < sl:                                                  # bounded inflate: never more than one slice in memory
            part = d.decompress(tail if tail else data[pos:pos + CH], sl - got); tail = d.unconsumed_tail
            if not tail:
                pos += CH
            if part:
                chunks.append(part); got += len(part)
        if k >= k_lo:
            jj, ii = np.nonzero(np.frombuffer(b"".join(chunks), np.uint8).reshape(ny, nx))
            pts.append(np.c_[ii, jj, np.full(len(ii), k)].astype(np.int16))
    P = (np.vstack(pts).astype(np.float64) + 0.5) * sp
    return P, sp, np.array([nx, ny]) * sp[:2]


# ---------------------------------------------------------------- 2 axis by N-fold self-similarity
def rotate(Pts, c, d, ang):
    d = d / np.linalg.norm(d); a = np.radians(ang); V = Pts - c
    return c + V * np.cos(a) + np.cross(d, V) * np.sin(a) + np.outer(V @ d, d) * (1 - np.cos(a))


def fit_axis(P, fov, N):
    D = np.unique(np.floor(P / (2 * 0.0368)).astype(np.int32), axis=0) * 0.0736 + 0.0368; tree = cKDTree(D)
    S = D[np.random.default_rng(0).choice(len(D), min(40000, len(D)), replace=False)]; zm = 0.5 * (P[:, 2].min() + P[:, 2].max()); step = 360.0 / N

    def f(x, angs=(step, -step, 2 * step, -2 * step), full=False, cap=0.6, pts=S):
        c = np.array([x[0], x[1], zm]); d = np.array([x[2], x[3], 1.0]); out = []
        for a in angs:
            R = rotate(pts, c, d, a); m = (R[:, 0] > 0.3) & (R[:, 0] < fov[0] - 0.3) & (R[:, 1] > 0.3) & (R[:, 1] < fov[1] - 0.3)
            out.append(np.minimum(tree.query(R[m], distance_upper_bound=cap)[0], cap))
        dd = np.concatenate(out); return (dd.mean(), np.median(dd), np.mean(dd > 0.15)) if full else dd.mean()
    xy = []                                                               # start: median of per-slice circle fits (biased by the FOV cut)
    for zz in np.arange(P[:, 2].min() + 1, P[:, 2].max() - 1, 1.0):
        sl = D[np.abs(D[:, 2] - zz) < 0.05]
        if len(sl) > 50:
            Am = np.c_[sl[:, 0], sl[:, 1], np.ones(len(sl))]; cc = np.linalg.lstsq(Am, sl[:, 0] ** 2 + sl[:, 1] ** 2, rcond=None)[0]; xy.append(cc[:2] / 2)
    xy0 = np.median(np.array(xy), axis=0); best = None; S1 = S[:10000]    # coarse grid with a WIDE cap (smooth objective), then fine
    for dx in np.arange(-4, 4.01, 0.5):
        for dy in np.arange(-4, 4.01, 0.5):
            v = f([xy0[0] + dx, xy0[1] + dy, 0, 0], angs=(step,), cap=2.5, pts=S1)
            best = (v, dx, dy) if best is None or v < best[0] else best
    r = minimize(f, [xy0[0] + best[1], xy0[1] + best[2], 0, 0], method="Nelder-Mead",
                 options=dict(xatol=1e-4, fatol=1e-6, maxiter=600, initial_simplex=np.array([[0, 0, 0, 0], [.5, 0, 0, 0], [0, .5, 0, 0], [0, 0, .01, 0], [0, 0, 0, .01]]) +
                              [xy0[0] + best[1], xy0[1] + best[2], 0, 0]))
    c = np.array([r.x[0], r.x[1], zm]); d = np.array([r.x[2], r.x[3], 1.0]); d /= np.linalg.norm(d)
    return c, d, dict(centre=c.tolist(), tilt_deg=float(np.degrees(np.arccos(d[2]))), sym_mean_mm=f(r.x, full=True)[0], sym_median_mm=f(r.x, full=True)[1],
                      sym_frac_gt_0p15=f(r.x, full=True)[2])


def to_axis_frame(P, c, d):
    """Points -> frame with the device axis = z through c (Rodrigues rotation of d onto z)."""
    v = np.cross(d, [0, 0, 1.0]); s, cth = np.linalg.norm(v), d[2]
    if s < 1e-12:
        return P - c
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / s; R = np.eye(3) + s * K + (1 - cth) * K @ K
    Q = (P - c) @ R.T; Q[:, 2] += c[2]; return Q


# ---------------------------------------------------------------- 4 profiles
def smooth_curve(Q, step=0.05):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    fr, fz = UnivariateSpline(s, Q[:, 0], s=SPLINE_S * len(Q)), UnivariateSpline(s, Q[:, 1], s=SPLINE_S * len(Q))
    ss = np.linspace(0, s[-1], int(s[-1] / step) + 1); return np.c_[fr(ss), fz(ss)]


def profiles(r, z):
    rb, zb = np.arange(8, 28.5, 0.02), np.arange(z.min() - 0.3, z.max() + 0.3, 0.02); rc, zc = 0.5 * (rb[1:] + rb[:-1]), 0.5 * (zb[1:] + zb[:-1])

    def dens(m, sig=4):
        H, _, _ = np.histogram2d(r[m], z[m], bins=(rb, zb)); return RegularGridInterpolator((rc, zc), gaussian_filter(H, sig), bounds_error=False, fill_value=0)

    def ridge_z(D, z0, z1, rlo, rhi):
        out = []
        for zz in np.arange(z0, z1, 0.05):
            rr = np.arange(rlo(zz), rhi, 0.01); v = D(np.c_[rr, np.full(len(rr), zz)])
            if len(rr) and v.max() > 2:
                out.append((rr[np.argmax(v)], zz))
        return np.array(out)
    D = dens(np.ones(len(r), bool)); top = z.max() - 0.05
    zy = DEV["y_z"]
    Ci = smooth_curve(ridge_z(D, zy, top, lambda _: DEV["inner_r"][0], DEV["inner_r"][1]))
    di = cKDTree(Ci).query(np.c_[r, z])[0]
    D2 = dens((di > 0.7) & (z < DEV["outer_zmax"]) & ~((r > DEV["anchor_r"]) & (z > DEV["anchor_z"])))
    cen = np.array(DEV["outer_centre"]); outer = []
    for a in np.radians(np.linspace(*DEV["outer_rays_deg"], 900)):
        rho = np.arange(*DEV["outer_rho"], 0.01); Q = cen + np.c_[rho * np.cos(a), rho * np.sin(a)]; v = D2(Q)
        if v.max() > 2:
            outer.append(Q[np.argmax(v)])
    outer = np.array(outer); rin = lambda zz: np.interp(zz, Ci[:, 1], Ci[:, 0]) + 0.45
    low = ridge_z(dens((di > 0.3) & (z < outer[0, 1] + 1), 3), Ci[0, 1] + 0.25, outer[0, 1], rin, 18.8)
    Co = smooth_curve(np.vstack([Ci[:1], low[low[:, 0] < outer[0, 0] - 0.05], outer]))
    return Ci, Co, di


def shell_coords(r, z, C):
    """(r, z) -> arc length s along the profile C and signed outward normal distance n."""
    sC = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]); T = np.gradient(C, sC, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    Nn = np.c_[T[:, 1], -T[:, 0]]; Nn *= np.sign(Nn[:, 0].mean()); Q = np.c_[r, z]; j = cKDTree(C).query(Q)[1]
    return sC[j] + np.einsum("ij,ij->i", Q - C[j], T[j]), np.einsum("ij,ij->i", Q - C[j], Nn[j]), sC


# ---------------------------------------------------------------- 5 fold + majority mask, 6 skeleton graph, 7 widths
def majority_mask(th_rel, s, keep, sC, C, ph, c, fov, N, dth=0.12, ds=0.04):
    step = 360.0 / N; u = (th_rel // step).astype(int) % N; tf = th_rel - step * u
    nt, ns = int(round(step / dth)), int(np.ceil((sC[-1] + 0.6) / ds)) + 1
    it = np.clip((tf / dth).astype(int), 0, nt - 1); js = np.clip(((s + 0.3) / ds).astype(int), 0, ns - 1)
    occ = np.zeros((N, ns, nt), bool); occ[u[keep], js[keep], it[keep]] = True
    occ = np.stack([binary_closing(o, np.ones((3, 3))) for o in occ])
    ss = (np.arange(ns) + 0.5) * ds - 0.3; rr = np.interp(ss, sC, C[:, 0]); tt = (np.arange(nt) + 0.5) * dth; cov = np.zeros_like(occ)
    for k in range(N):
        a = np.radians(tt[None, :] + step * k + ph); X = c[0] + rr[:, None] * np.cos(a); Y = c[1] + rr[:, None] * np.sin(a)
        cov[k] = (X > 0.3) & (X < fov[0] - 0.3) & (Y > 0.3) & (Y < fov[1] - 0.3)
    ncov = cov.sum(0); frac = np.where(ncov > 0, (occ & cov).sum(0) / np.maximum(ncov, 1), 0.0)
    B = gaussian_filter(np.concatenate([frac] * 3, 1), MASK_SIGMA)[:, nt:2 * nt] >= 0.5          # smoothed periodic mask
    B = binary_opening(binary_closing(np.concatenate([B] * 3, 1), np.ones((3, 3))), np.ones((2, 2)))[:, nt:2 * nt]
    agree = [np.mean((occ[k] == B)[cov[k] & (gaussian_filter(frac, 2) > 0.05)]) for k in range(N) if cov[k].any()]
    return B, frac, ncov, dict(dth=dth, ds=ds, s0=-0.3, units_visible_min=int(ncov.min()), units_visible_median=float(np.median(ncov)),
                               unit_agreement_mean=float(np.mean(agree)), unit_agreement_min=float(np.min(agree)))


def skeleton_struts(B, g, sC, C, N):
    """Periodic mask -> skeleton graph -> list of (theta_rel deg array, s array) of the reference unit, replicated N times."""
    step = 360.0 / N; nt = B.shape[1]; Sk = skeletonize(np.concatenate([B] * 3, 1)); pix = np.argwhere(Sk)            # (row = s, col = theta)
    idx = -np.ones(Sk.shape, int); idx[pix[:, 0], pix[:, 1]] = np.arange(len(pix))
    nb = [[] for _ in pix]
    for i, (a, b) in enumerate(pix):
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                if (da or db) and 0 <= a + da < Sk.shape[0] and 0 <= b + db < Sk.shape[1] and idx[a + da, b + db] >= 0:
                    nb[i].append(idx[a + da, b + db])
    deg = np.array([len(n) for n in nb]); rr = lambda s_: np.interp(s_, sC, C[:, 0])
    phys = lambda p: np.c_[np.radians((p[:, 1] - nt) * g["dth"]) * rr(p[:, 0] * g["ds"] + g["s0"]), p[:, 0] * g["ds"] + g["s0"]]   # ~physical (u, s)
    # junction clusters (degree >= 3 pixels within merge distance) and end pixels
    J = np.flatnonzero(deg >= 3); lab = -np.ones(len(pix), int)
    if len(J):
        PJ = phys(pix[J]); cl = -np.ones(len(J), int); nc = 0
        for i in range(len(J)):
            if cl[i] < 0:
                stack = [i]; cl[i] = nc
                while stack:
                    k = stack.pop()
                    for m in cKDTree(PJ).query_ball_point(PJ[k], DEV["merge_mm"]):
                        if cl[m] < 0:
                            cl[m] = nc; stack.append(m)
                nc += 1
        lab[J] = cl
    for e in np.flatnonzero(deg == 1):
        lab[e] = lab.max() + 1
    node_xy = {k: pix[lab == k].mean(0) for k in np.unique(lab[lab >= 0])}
    # trace edges between node pixels
    seen, edges = set(), []
    for start in np.flatnonzero(lab >= 0):
        for n0 in nb[start]:
            if lab[n0] == lab[start] or (start, n0) in seen:
                continue
            path, prev, cur = [start], start, n0
            while lab[cur] < 0:
                path.append(cur); nxt = [m for m in nb[cur] if m != prev and m not in path[-3:]]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
            path.append(cur); seen.add((start, n0)); seen.add((cur, path[-2]))
            if lab[cur] >= 0 and lab[cur] != lab[start]:
                edges.append((lab[start], lab[cur], path))
    # unique edges, spur pruning (terminal branches shorter than spur_mm)
    uniq = {}
    for a, b, p in edges:
        key = (min(a, b), max(a, b), len(p))
        uniq.setdefault(key, (a, b, p))
    edges = list(uniq.values()); ndeg = {}
    for a, b, _ in edges:
        ndeg[a] = ndeg.get(a, 0) + 1; ndeg[b] = ndeg.get(b, 0) + 1
    length = lambda p: float(np.sum(np.linalg.norm(np.diff(phys(pix[p]), axis=0), axis=1)))
    keep = [(a, b, p) for a, b, p in edges if not ((ndeg[a] == 1 or ndeg[b] == 1) and length(p) < DEV["spur_mm"])]
    out = []
    for a, b, p in keep:
        Pp = np.vstack([node_xy[a], pix[p[1:-1]], node_xy[b]]) if len(p) > 2 else np.vstack([node_xy[a], node_xy[b]])
        th = (Pp[:, 1] - nt) * g["dth"]; s_ = Pp[:, 0] * g["ds"] + g["s0"]; tm = 0.5 * (th.min() + th.max())
        if not (0.0 <= tm < step):
            continue                                                     # reference unit: edge midpoint inside [0, step)
        q = phys(Pp); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        if L[-1] < 0.2:
            continue
        n = max(int(L[-1] / 0.25), 4); ll = np.linspace(0, L[-1], n + 1); sm = lambda v: UnivariateSpline(L, v, s=len(L) * 0.0004)(ll) if len(L) > 5 else np.interp(ll, L, v)
        th_s, s_s = sm(th), sm(s_); th_s[[0, -1]], s_s[[0, -1]] = th[[0, -1]], s_[[0, -1]]          # ends stay on the junction nodes
        out.append((th_s, s_s))
    return out, len(edges) - len(keep)


def strut_width(B, g, th, s, sC, C):
    """Chord across the mask along the physical in-surface normal at mid-span samples -> median width (mm)."""
    nt = B.shape[1]; Bt = np.concatenate([B] * 3, 1); rr = lambda s_: np.interp(s_, sC, C[:, 0])
    u = np.radians(th) * rr(s); du, dsv = np.gradient(u), np.gradient(s); L = np.hypot(du, dsv) + 1e-12; nu, nsv = -dsv / L, du / L
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(u), np.diff(s)))]); mid = (arc > 0.8) & (arc < arc[-1] - 0.8)
    if mid.sum() < 2:
        mid = (arc > 0.25 * arc[-1]) & (arc < 0.75 * arc[-1])
    w = []
    for i in np.flatnonzero(mid):
        tt = np.arange(-1.2, 1.2001, 0.01); su = s[i] + tt * nsv[i]; tu = th[i] + np.degrees(tt * nu[i] / rr(su))
        row = np.clip(((su - g["s0"]) / g["ds"]).astype(int), 0, Bt.shape[0] - 1); col = np.clip((tu / g["dth"]).astype(int) + nt, 0, Bt.shape[1] - 1)
        inside = Bt[row, col]; c0 = len(tt) // 2
        if not inside[c0]:
            continue
        lo = c0
        while lo > 0 and inside[lo - 1]:
            lo -= 1
        hi = c0
        while hi < len(tt) - 1 and inside[hi + 1]:
            hi += 1
        w.append((hi - lo + 1) * 0.01)
    return float(np.median(w)) if w else np.nan


# ---------------------------------------------------------------- 8 paddles, 9 anchors
def centre_line_by_angle(r, z, thf, cen, a0, a1, n=120):
    """Centroid (r, z, theta) of points in angular bins around an r-z centre (curved members)."""
    a = np.degrees(np.arctan2(z - cen[1], r - cen[0])); out = []
    for lo, hi in zip(np.linspace(a0, a1, n)[:-1], np.linspace(a0, a1, n)[1:]):
        m = (a >= min(lo, hi)) & (a < max(lo, hi))
        if m.sum() > 30:
            out.append((r[m].mean(), z[m].mean(), np.degrees(np.angle(np.mean(np.exp(1j * np.radians(thf[m])))))))
    return np.array(out)


def anchor_section(ra, za, ta, unit, Ac, L, N, root_skip=1.5, tip_skip=1.6, ds=0.25, half=0.12):
    """ARM CROSS-SECTION of the anchors (scan scale): per anchor and per station along the centre line (root and flattened tip excluded), the
    metal points within +-half mm of the plane normal to the arm tangent -> t = extent along the in-plane (r-z) normal = thickness in the bending
    plane of the J-arm, b = circumferential extent = width; robust extent (p98 - p2) / 0.96 (as the strut thickness). Median per anchor, then
    median over the anchors in the field of view (robust to a partially visible anchor)."""
    rows = []
    for s0 in np.arange(root_skip, L[-1] - tip_skip, ds):
        i = int(np.searchsorted(L, s0)); p0 = Ac[i, :2]; tg = Ac[min(i + 2, len(Ac) - 1), :2] - Ac[max(i - 2, 0), :2]; tg /= np.linalg.norm(tg)
        rel = np.c_[ra - p0[0], za - p0[1]]; along, across = rel @ tg, rel @ np.array([-tg[1], tg[0]])
        for k in range(N):
            sel = (np.abs(along) < half) & (unit == k) & (np.abs(across) < 1.2)
            if sel.sum() >= 30:
                circ = np.radians(ta[sel] - np.median(ta[sel])) * ra[sel]
                rows.append((k, (np.percentile(across[sel], 98) - np.percentile(across[sel], 2)) / 0.96, (np.percentile(circ, 98) - np.percentile(circ, 2)) / 0.96))
    R_ = np.array(rows); per = np.array([np.median(R_[R_[:, 0] == k, 1:], axis=0) for k in range(N) if (R_[:, 0] == k).any()])
    return float(np.median(per[:, 0])), float(np.median(per[:, 1])), dict(anchors_measured=int(len(per)), sections=int(len(R_)), per_anchor_t_b=per.tolist(),
                                                                          t_p10_p90=np.percentile(R_[:, 1], [10, 90]).tolist(), b_p10_p90=np.percentile(R_[:, 2], [10, 90]).tolist())


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py")); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seg", default=str(cfg.FEA / "inputs" / "Segmentation.seg.nrrd")); ap.add_argument("--z", type=float, nargs=2, default=(0.0, 36.5))
    ap.add_argument("--out", default="evoque_44_ct_lc"); ap.add_argument("--size_scan", type=float, default=48.0); ap.add_argument("--size", type=float, default=44.0)
    ap.add_argument("--hs", type=float, default=cfg.SKIRT_H)
    a = ap.parse_args(); out = cfg.DEVICES / a.out; out.mkdir(parents=True, exist_ok=True); N = DEV["N"]; step = 360.0 / N;  delta=(a.size-a.size_scan)/2.0
    assert delta > -SIZE_RAMP, f"size {a.size}: inward move {delta:g} mm would let the outer frame cross the inner one (must be > -{SIZE_RAMP} mm)"
    P, sp, fov = read_points(a.seg, *a.z); print(f"1 points: {len(P)} metal voxels ({len(P) * np.prod(sp):.1f} mm3), z {P[:, 2].min():.2f}-{P[:, 2].max():.2f} mm")
    c, d, ax_qc = fit_axis(P, fov, N)
    print(f"2 axis: centre ({c[0]:.3f}, {c[1]:.3f}), tilt {ax_qc['tilt_deg']:.3f} deg; {N}-fold self-similarity mean {ax_qc['sym_mean_mm']:.3f} / median "
          f"{ax_qc['sym_median_mm']:.3f} mm, {100 * ax_qc['sym_frac_gt_0p15']:.1f} % > 0.15 mm")
    Q = to_axis_frame(P, c, d); r, z = np.hypot(Q[:, 0], Q[:, 1]), Q[:, 2]; th = np.degrees(np.arctan2(Q[:, 1], Q[:, 0])) % 360
    m = z < z.min() + 2.0; ph = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(N * th[m]))))) / N % step)
    th_rel = (th - ph) % 360; print(f"3 phase: atrial-end members (paddles) at {ph:.2f} deg + k {step:g}")
    Ci, Co, di = profiles(r, z)
    do = cKDTree(Co).query(np.c_[r, z])[0]; part = np.full(len(r), -1)
    part[(di < 0.8) & (di <= do)] = 1; part[(do < 0.8) & (do < di)] = 0; part[(z < Ci[0, 1] - 0.2) & (r < DEV["paddle_r"])] = 2
    part[(part == -1) & (r > Ci[:, 0].max()) & (z > DEV["anchor_z"])] = 3; part[(part == 0) & (r > DEV["anchor_r"]) & (z > DEV["anchor_z"])] = 3
    print(f"4 profiles: inner r {Ci[:, 0].min():.2f}-{Ci[:, 0].max():.2f} z {Ci[0, 1]:.2f}-{Ci[-1, 1]:.2f}; outer r {Co[:, 0].min():.2f}-{Co[:, 0].max():.2f} "
          f"z {Co[0, 1]:.2f}-{Co[-1, 1]:.2f}; points outer/inner/paddle/anchor/other " + "/".join(str(int((part == k).sum())) for k in (0, 1, 2, 3, -1)))
    # ---- frames: fold, majority mask, skeleton, widths, thickness
    surf = {}
    for sid, (nm, C, pk) in enumerate((("outer", Co, 0), ("inner", Ci, 1))):
        s, n, sC = shell_coords(r, z, C); keep = (part == pk) & (np.abs(n) < DEV["shell"]) & (s > -0.3) & (s < sC[-1] + 0.3)
        B, frac, ncov, g = majority_mask(th_rel, s, keep, sC, C, ph, c, fov, N)
        struts, n_spur = skeleton_struts(B, g, sC, C, N)
        W = np.array([strut_width(B, g, t_, s_, sC, C) for t_, s_ in struts])
        tl = []                                                          # thickness: through-thickness spread in small cells, per unit (no mixing)
        u = (th_rel // step).astype(int)
        for k in range(N):
            mk = keep & (u == k)
            if mk.sum() < 5000:
                continue
            key = (np.floor(th_rel[mk] / 0.5) * 100000 + np.floor(s[mk] / 0.25)).astype(np.int64); o = np.argsort(key); ks, nn = key[o], n[mk][o]
            cuts = np.flatnonzero(np.diff(ks)) + 1
            for grp in np.split(nn, cuts):
                if len(grp) > 40:
                    tl.append((np.percentile(grp, 98) - np.percentile(grp, 2)) / 0.96)
        T = float(np.median(tl))
        surf[nm] = dict(C=C, sC=sC, B=B, frac=frac, ncov=ncov, g=g, struts=struts, W=W, T=T, n_spur=n_spur)
        print(f"5-7 {nm}: units visible min {g['units_visible_min']} / median {g['units_visible_median']:.0f}, unit agreement {g['unit_agreement_mean']:.3f} "
              f"(min {g['unit_agreement_min']:.3f}); {len(struts)} struts per unit ({n_spur} spurs pruned), width p10/p50/p90 "
              f"{np.nanpercentile(W, 10):.3f}/{np.nanpercentile(W, 50):.3f}/{np.nanpercentile(W, 90):.3f} mm, thickness {T:.3f} mm (scan scale)")
    # ---- paddles (straight members)
    mp = part == 2; tp = (th_rel[mp] + step / 2) % step - step / 2; zp = z[mp]; rp = r[mp]
    zb = np.arange(zp.min(), Ci[0, 1] + 0.01, 0.1); cl, wd = [], []
    for lo in zb[:-1]:
        mm = (zp >= lo) & (zp < lo + 0.1)
        if mm.sum() > 20:
            cl.append((rp[mm].mean(), lo + 0.05)); wd.append((np.percentile(tp[mm], 98) - np.percentile(tp[mm], 2)) / 0.96 * np.radians(1) * rp[mm].mean())
    cl, wd = np.array(cl), np.array(wd); stem = wd < 1.3 * np.median(wd)
    base, end = np.array([np.interp(Ci[0, 1], Ci[:, 1], Ci[:, 0]), Ci[0, 1]]), cl[0]
    pad = dict(len=float(np.hypot(*(end - base))), W=float(np.median(wd[stem])), lean_deg=float(np.degrees(np.arctan2(end[0] - base[0], base[1] - end[1]))),
               T=float(surf["inner"]["T"]), knobs_ignored=int((~stem).sum()))
    print(f"8 paddles: length {pad['len']:.2f} mm, stem width {pad['W']:.3f} mm, lean {pad['lean_deg']:.1f} deg (inward < 0); knob rows ignored {pad['knobs_ignored']}")
    # ---- anchors: centre line (root on the inner frame -> tip), tip simplified, ball as in the replica
    ma = part == 3; ta = (th_rel[ma] % step) - step / 2                  # anchor at theta_rel = step/2 -> ta ~ 0
    ca = DEV["anchor_centre"]; Ac = centre_line_by_angle(r[ma], z[ma], ta, ca, 185, -60)
    Ac = Ac[np.argsort(-np.degrees(np.arctan2(Ac[:, 1] - ca[1], Ac[:, 0] - ca[0])))]
    root = np.argmin(np.abs(Ac[:, 0] - np.interp(Ac[:, 1], Ci[:, 1], Ci[:, 0])))
    Ac = Ac[root:]; L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Ac[:, :2], axis=0), axis=1))])
    tip_cut = 0.8                                                       # mm of flattened tip removed (simplified end)
    k_end = np.flatnonzero(L <= L[-1] - tip_cut)[-1]; An = Ac[:k_end + 1]
    print(f"9 anchors: centre line {len(An)} pts, arm length {L[k_end]:.2f} mm (scan scale; {tip_cut} mm flattened tip cut), root r {An[0, 0]:.2f} z {An[0, 1]:.2f}, "
          f"tip r {An[-1, 0]:.2f} z {An[-1, 1]:.2f}, angular drift {np.ptp(An[:, 2]):.2f} deg")
    arm_t_s, arm_b_s, arm_qc = anchor_section(r[ma], z[ma], ta, (th_rel[ma] // step).astype(int), Ac, L, N)   # 9b measured arm section (bending stiffness)
    print(f"9b anchor arm section: t {arm_t_s:.3f} mm (bending plane) x b {arm_b_s:.3f} mm (width), scan scale; {arm_qc['anchors_measured']} anchors, "
          f"{arm_qc['sections']} sections, t p10-p90 {arm_qc['t_p10_p90'][0]:.3f}-{arm_qc['t_p10_p90'][1]:.3f} mm")
    # ---- 10 size rule (MEASURED): inner frame, paddles, sections, height fixed; outer frame + anchors moved radially by delta
    Co_s = np.c_[size_map(Co[:, 0], Co[:, 1], Ci, delta), Co[:, 1]]
    sC_o = surf["outer"]["sC"]; sC_s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Co_s, axis=0), axis=1))])
    g0 = An[0, 0] - np.interp(An[0, 1], Ci[:, 1], Ci[:, 0])            # anchor ROOT gap: the root is fixed to the (size-independent) inner frame
    An_r, tip_r = size_map(An[:, 0] - g0, An[:, 1], Ci, delta) + g0, float(size_map(Ac[-1, 0] - g0, Ac[-1, 1], Ci, delta) + g0)   # ramp from the root
    print(f"10 size rule: {a.size_scan:g} -> {a.size:g} mm: outer frame + anchors {delta:+.2f} mm (ramp {SIZE_RAMP} mm from the inner frame); outer r max "
          f"{Co[:, 0].max():.2f} -> {Co_s[:, 0].max():.2f}, anchor root r {An[0, 0]:.2f} -> {An_r[0]:.2f}, tip r {Ac[-1, 0]:.2f} -> {tip_r:.2f}; inner frame, sections, height unchanged")
    # ---- natural + package frames (NO scaling), z0 by the room-skin widest band (replica STL reference)
    zn = lambda zz: -np.asarray(zz)                                     # natural: atrium up (paddles at the top)
    prof_o, prof_i = fd.Profile(Co_s[:, 0], zn(Co_s[:, 1])), fd.Profile(Ci[:, 0], zn(Ci[:, 1]))
    T_out, T_in = surf["outer"]["T"], surf["inner"]["T"]; t_pet = cfg.PET["t"]; face = -(T_out / 2 + 0.02)
    skin_r = prof_o.r + (face + cfg.NATIVE_LEAFLET_THICKNESS) * prof_o.n[:, 0]; skin_z = prof_o.z + (face + cfg.NATIVE_LEAFLET_THICKNESS) * prof_o.n[:, 1]
    band = skin_z[skin_r >= skin_r.max() - 0.1]; zmid_nat = 0.5 * (band.min() + band.max())
    try:
        d02 = load_module("02_device"); _, zmid_ref, _ = d02.expander_profile(d02.measure(cfg.EVOQUE), 44, cfg.NATIVE_LEAFLET_THICKNESS); zmid_ref = float(zmid_ref)   # heights are not scaled with the size
    except Exception as e:                                               # no replica package: keep the band at z_pkg = 0
        print("   (replica STL band not available:", e, ") -> widest band at z_pkg 0"); zmid_ref = 0.0
    z0 = zmid_ref + zmid_nat                                             # z_pkg = z0 - z_nat
    rot = 90.0; th_nat = lambda t_rel: np.asarray(t_rel) + step / 2     # paddles at step/2 (replica tip_ang), anchors at 0
    struts = []
    for sid, nm in ((0, "outer"), (1, "inner")):
        S_ = surf[nm]
        for (t_, s_), w in zip(S_["struts"], S_["W"]):
            for k in range(N):
                struts.append((sid, th_nat(t_ + step * k), remap_arc(s_, sC_o, sC_s) if sid == 0 else s_, float(w)))
    tip_ang = np.array([step / 2 + step * k for k in range(N)])
    W_all = np.concatenate([surf[nm]["W"] for nm in ("outer", "inner")])
    hex_h = float(np.clip(round(np.nanmedian(W_all) / HEX_ACROSS, 3), 0.12, 0.35))     # same elements across the strut as the replica mesh (0.70 / 0.26)
    junction_r = float(round(JUNC_RATIO * np.nanmedian(W_all), 3))
    fd.save_pattern(out / "pattern.npz", prof_o, prof_i, struts, T=T_in, T_surf=np.array([T_out, T_in]), tip_ang=tip_ang, tip_lean_deg=pad["lean_deg"],
                    tip_len=pad["len"], tip_W=pad["W"], tip_r0=base[0], tip_z0=float(zn(base[1])), rot_deg=rot, z_nat_to_pkg=z0, N=N,
                    tie_outer_ends=np.array(["top"]), hex_h=hex_h, junction_r=junction_r)
    # anchors in PACKAGE coordinates (reference anchor at natural 0 deg -> package rot deg); MEASURED ball, same for every size
    ball_r=cfg.ANCHOR_BALL_D/2; arm_r=(arm_b_s+arm_t_s+2*cfg.ANCHOR_CONTACT_PAD)/4 # MEASURED ball (fixed for every size); arm contact tube = mean half-dimension of the PADDED measured section
    An_nat = np.c_[An_r * np.cos(np.radians(An[:, 2])), An_r * np.sin(np.radians(An[:, 2])), zn(An[:, 1])]
    path = fd.to_pkg(An_nat, rot, z0); tng = path[-1] - path[-4]; tng /= np.linalg.norm(tng)
    tip_full = fd.to_pkg(np.array([[tip_r * np.cos(np.radians(Ac[-1, 2])), tip_r * np.sin(np.radians(Ac[-1, 2])), float(zn(Ac[-1, 1]))]]), rot, z0)[0]
    ball_c = tip_full - ball_r * tng                                    # far side of the ball = measured tip
    np.savez(out / "anchors.npz", path=path, ball_c=ball_c, ball_r=ball_r, arm_r=arm_r, angle0_deg=rot, angles_deg=np.array([(rot + step * k) % 360 for k in range(N)]),
             n=N, source="microCT centre line (root on the inner frame -> tip), flattened tip cut, MEASURED ball (cfg.ANCHOR_BALL_D, all sizes), arm contact = measured section + cfg.ANCHOR_CONTACT_PAD",
             arm_t=arm_t_s, arm_b= arm_b_s, tip=tip_full, tip_dir=tng)   # tip + direction: 02b re-places the fixed-size ball at any device size
    # ---- skirt + room skin (SYNTHETIC, replica rule) on the CT outer profile
    s_lo, s_hi = 0.4, float(prof_o.s[-1]); nth = N * 2 * int(round(2 * np.pi * float(prof_o.r.max()) / a.hs / (2 * N)))

    def grid(prof, offset, every=1):
        ns = int(np.ceil((s_hi - s_lo) / a.hs)); ns += ns % 2; ss = np.linspace(s_lo, s_hi, ns + 1)[::every]; tt = (np.arange(nth) * 360.0 / nth)[::every]
        TT, SS = np.meshgrid(tt, ss); Pp, Nn = prof.eval(TT, SS); X = fd.to_pkg((Pp + offset * Nn).reshape(-1, 3), rot, z0); n_s, n_t = len(ss), len(tt)
        Qg = np.array([(i * n_t + j, i * n_t + (j + 1) % n_t, (i + 1) * n_t + (j + 1) % n_t, (i + 1) * n_t + j) for i in range(n_s - 1) for j in range(n_t)])
        cq = X[Qg].mean(1); nq = np.cross(X[Qg[:, 1]] - X[Qg[:, 0]], X[Qg[:, 3]] - X[Qg[:, 0]])
        return (X, Qg[:, ::-1]) if np.mean(np.einsum("ij,ij->i", nq[:, :2], cq[:, :2])) < 0 else (X, Qg)
    Xs, Qs = grid(prof_o, face - t_pet / 2); Xk, Qk = grid(prof_o, face + cfg.NATIVE_LEAFLET_THICKNESS, every=2)
    np.savez(out / "skirt.npz", Xs=Xs, Qs=Qs, Xk=Xk, Qk=Qk, hs=a.hs, t=t_pet)
    # ---- QC: reconstruction vs scan (scan scale, folded), sizes, volume, node estimate
    qc = dict(axis=ax_qc, phase_deg=ph, size_rule=dict(size_scan=a.size_scan,size=a.size,delta_mm=delta,ramp_mm=SIZE_RAMP), profiles=dict(inner_r=[float(Ci[:, 0].min()), float(Ci[:, 0].max())], outer_r_max=float(Co[:, 0].max()),
              outer_face_d_scan_mm=float(2 * (Co[:, 0].max() + surf["outer"]["T"] / 2))))
    for nm in ("outer", "inner"):
        S_ = surf[nm]; pk = 0 if nm == "outer" else 1; s, n, sC = shell_coords(r, z, S_["C"]); mk = (part == pk) & (np.abs(n) < DEV["shell"])
        rr = lambda s_: np.interp(s_, sC, S_["C"][:, 0]); tf = th_rel[mk] % step
        cen_pts = np.vstack([np.c_[np.radians(t_ + step * k) * rr(s_), s_] for t_, s_ in S_["struts"] for k in (-1, 0, 1)])
        cw = np.concatenate([np.full(len(t_), w) for (t_, _), w in zip(S_["struts"], S_["W"]) for k in (-1, 0, 1)])
        dd, jj = cKDTree(cen_pts).query(np.c_[np.radians(tf) * rr(s[mk]), s[mk]])
        inside = dd <= cw[jj] / 2 + 0.15
        smp = cen_pts[np.abs(cen_pts[:, 0] - np.radians(step / 2) * rr(cen_pts[:, 1])) < np.radians(step / 2) * rr(cen_pts[:, 1])]
        back = cKDTree(np.c_[np.radians(tf) * rr(s[mk]), s[mk]]).query(smp)[0]
        L_ = sum(float(np.sum(np.hypot(np.diff(np.radians(t_) * rr(s_)), np.diff(s_)))) for t_, s_ in S_["struts"])
        vol = L_ * float(np.nanmedian(S_["W"])) * S_["T"] * N
        qc[nm] = dict(units=S_["g"], struts_per_unit=len(S_["struts"]), spurs_pruned=S_["n_spur"], width_scan_mm=dict(zip(("p10", "p50", "p90"), np.nanpercentile(S_["W"], [10, 50, 90]).tolist())),
                      thickness_scan_mm=S_["T"], metal_within_0p15mm_of_struts_pct=100 * float(inside.mean()), centreline_with_metal_within_0p15_pct=100 * float(np.mean(back < 0.15)),
                      strut_length_per_unit_scan_mm=L_, volume_reconstructed_scan_mm3=vol)
        print(f"QC {nm}: {qc[nm]['metal_within_0p15mm_of_struts_pct']:.1f} % of metal within 0.15 mm of a reconstructed strut, "
              f"{qc[nm]['centreline_with_metal_within_0p15_pct']:.1f} % of centre-line points on metal; strut length {L_:.1f} mm per unit")
    hexes = 1.2 * sum( qc[nm]["strut_length_per_unit_scan_mm"] * N * qc[nm]["width_scan_mm"]["p50"] for nm in ("outer", "inner")) / hex_h ** 2
    qc["node_estimate_02d"] = dict(hex_h=hex_h, junction_r=junction_r, quads=int(hexes), nodes_NL3=int(hexes * 4), nodes_NL2=int(hexes * 3))
    qc["skirt"] = dict(elements=int(len(Qs)), skin_nodes=int(len(Xk)), skin_r_max_mm=float(np.hypot(Xk[:, 0], Xk[:, 1]).max()))
    zc_ = (Ci[:, 1] > Ci[0, 1] + 5) & (Ci[:, 1] < Ci[-1, 1] - 5)        # cylindrical part of the inner frame (away from the Y and the crowns)
    qc["sizes_pkg"] = dict(T_out=T_out, T_in=T_in, W_out_p50=qc["outer"]["width_scan_mm"]["p50"], W_in_p50=qc["inner"]["width_scan_mm"]["p50"],
                           outer_face_d_mm=2 * (float(Co_s[:, 0].max()) + T_out / 2), paddle=dict(len=pad["len"], W=pad["W"], lean_deg=pad["lean_deg"]),
                           anchor_arm_len=float(np.sum(np.linalg.norm(np.diff(An_nat, axis=0), axis=1))), ball_r=ball_r, arm_r=arm_r, anchor_arm_t=arm_t_s,
                           anchor_arm_b=arm_b_s, inner_lumen_d_mm=[2 * (float(Ci[zc_, 0].min()) - T_in / 2), 2 * (float(Ci[zc_, 0].max()) - T_in / 2)],
                           height_mm=float(z.max() - z.min()))
    qc["spec_check"] = dict(outer_face_d_vs_size_mm=qc["sizes_pkg"]["outer_face_d_mm"] - a.size, height_vs_33_mm=qc["sizes_pkg"]["height_mm"] - 33.0,
                            note="Edwards technical sheet: height 33 mm and 28 mm valve (leaflet) diameter for every size; metal inner face = lumen + skirt/sewing")
    qc["anchor_section_scan_mm"] = dict(t=arm_t_s, b=arm_b_s, **arm_qc)
    ok = (ax_qc["sym_median_mm"] < 0.08 and min(qc[k]["metal_within_0p15mm_of_struts_pct"] for k in ("outer", "inner")) > 90
          and min(qc[k]["units"]["unit_agreement_mean"] for k in ("outer", "inner")) > 0.75 and qc["node_estimate_02d"]["nodes_NL3"] < 140000)
    qc["verdict"] = "PASS" if ok else "CHECK"
    meta = dict(name=a.out, source=f"microCT segmentation {Path(a.seg).name} (z {a.z[0]}-{a.z[1]} mm = lower stent, {a.size_scan:g} mm device)", size_mm=a.size,
                size_scan_mm=a.size_scan, size_rule="measured: inner frame/paddles/sections/height fixed, outer frame + anchors radial delta (ramp)", symmetry_N=N, strut_T=dict(outer=T_out, inner=T_in), device_windows=DEV, mask_sigma_px=MASK_SIGMA,
                measured=["frame strut pattern (fold of all visible units, majority vote)", "profiles", "strut widths", "thickness per frame", "paddle stems", "anchor centre lines", "anchor arm cross-section (t, b)"],
                synthetic=["skirt = replica rule on the CT outer profile (PET, Bressloff)", "room skin = fabric + 1 mm",
                           "anchor arm contact envelope = measured section + 0.5 mm per dimension (fabric)"], simplified=["paddle knobs ignored (straight paddle stems)", f"anchor flattened tip ({tip_cut} mm) cut",
                           "struts on two surfaces of revolution (scan mid-surface offset p5-p95 ~ +-0.2 mm)", "constant width per strut (median mid-span)"],
                outer_tied_ends="atrial (Y junction) only: ventricular crowns FREE", z0_pkg=z0, widest_band_ref_z_pkg=zmid_ref, qc=qc)
    (out / "device.json").write_text(json.dumps(meta, indent=1, default=float))
    # ---- views: centre lines (package), skirt, skin, anchors; fold PNG
    C3, lines, o = [], [], 0
    for sid, t_, s_, _ in struts:
        Pp = fd.to_pkg((prof_o if sid == 0 else prof_i).eval(t_, s_)[0], rot, z0); C3.append(Pp); lines += [(o + i, o + i + 1) for i in range(len(Pp) - 1)]; o += len(Pp)
    fd.write_vtp(out / "pattern_centrelines.vtp", np.vstack(C3), lines); fd.write_vtp(out / "skirt.vtp", Xs, Qs); fd.write_vtp(out / "skin.vtp", Xk, Qk)
    Ap = np.vstack([fd.to_pkg(fd.to_pkg(path, -rot, z0) @ np.array([[np.cos(np.radians(step * k)), np.sin(np.radians(step * k)), 0], [-np.sin(np.radians(step * k)), np.cos(np.radians(step * k)), 0], [0, 0, 1]]), rot, z0) for k in range(N)])
    fd.write_vtp(out / "anchors_centrelines.vtp", Ap, [(k * len(path) + i, k * len(path) + i + 1) for k in range(N) for i in range(len(path) - 1)])
    fig, axs = plt.subplots(1, 3, figsize=(24, 10))
    for ax_, nm in zip(axs[:2], ("outer", "inner")):
        S_ = surf[nm]; g = S_["g"]; ax_.imshow(S_["frac"], origin="lower", aspect="auto", extent=(0, step, g["s0"], g["s0"] + S_["frac"].shape[0] * g["ds"]), cmap="Greys", vmin=0, vmax=1)
        ax_.contour(np.linspace(0, step, S_["B"].shape[1]), g["s0"] + np.arange(S_["B"].shape[0]) * g["ds"], S_["B"].astype(float), [0.5], colors="b", linewidths=0.6)
        for t_, s_ in S_["struts"]:
            ax_.plot(t_, s_, "r-", lw=1)
        ax_.set_xlim(0, step); ax_.set_title(f"{nm}: majority fraction (grey), smoothed mask (blue), struts (red)"); ax_.set_xlabel("theta from paddle (deg)"); ax_.set_ylabel("s (mm, scan)")
    sel = np.random.default_rng(0).random(len(r)) < 0.1
    axs[2].scatter(r[sel], z[sel], s=0.05, c=part[sel], cmap="tab10"); axs[2].plot(Ci[:, 0], Ci[:, 1], "r-"); axs[2].plot(Co[:, 0], Co[:, 1], "b-"); axs[2].plot(An[:, 0], An[:, 1], "g-", lw=2)
    axs[2].set_title("r-z: profiles (inner red, outer blue), anchor centre line (green)"); axs[2].set_xlabel("r (mm, scan)"); axs[2].set_ylabel("z (mm, scan)")
    plt.tight_layout(); plt.savefig(out / "device_qc.png", dpi=70)
    print(f"10-11 package {a.out}: delta {delta:+.2f} mm, T outer/inner {T_out:.3f}/{T_in:.3f} mm, outer face D {qc['sizes_pkg']['outer_face_d_mm']:.2f} mm, inner lumen D "
          f"{qc['sizes_pkg']['inner_lumen_d_mm'][0]:.2f}-{qc['sizes_pkg']['inner_lumen_d_mm'][1]:.2f} mm, height {qc['sizes_pkg']['height_mm']:.2f} mm, z0 {z0:.3f}; "
          f"{len(struts)} struts; skirt {len(Qs)} S4R, skin {len(Xk)} nodes (r max {qc['skirt']['skin_r_max_mm']:.2f}); 02d estimate ~{qc['node_estimate_02d']['nodes_NL3']} nodes (NL3) "
          f"-> {qc['verdict']}  ({out})")


if __name__ == "__main__":
    main()
