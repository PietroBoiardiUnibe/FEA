"""
03l_native_inp.py - native tricuspid leaflets as explicit FE parts, added on top of a FROZEN force-BC deck (03c output).

Writes runs/<id>/deploy_<level>_<tag>_<suffix>/<id>_<level>_<tag>_<suffix>.inp + _info.json + native_leaflets.vtp (mid-surface)
+ native_leaflets_solid.vtu + room_skin_moved.vtp + native_qc.json. Everything of the frozen deck is kept (landing, crimp, wall, device,
device-wall contact), except:
  1. ROOM SKIN: the 1 mm room skin (implicit leaflet layer, cfg.NATIVE_LEAFLET_THICKNESS) is moved inward to room_new (0.1 mm) along its
     outward normal; it keeps its *EQUATION drive. The leaflets now provide that layer explicitly.
  2. NATIVE LEAFLETS: three idealised semilunar sheets (SEPTAL, POSTERIOR, ANTERIOR) of thickness t (default 0.5 mm), ONE element through t.
     - HINGE: row 0 on the smoothed annulus line (per-angle mean (r, z) of the wall tv_annulus nodes, 120 bins) projected onto the inner wall;
       *TIE (ADJUST=NO) of the hinge bottom + top nodes to WALL_INNER (built-in hinge).
     - SECTORS: from the anteroseptal commissure (RVOT direction) toward the IVC side: NATIVE_FRAC of the hinge perimeter (Sukumaran 2019).
     - HEIGHT: semilunar h(u) = H sqrt(1 - (2u - 1)^2), H = cadaveric means (Sukumaran 2019 centre, Skwarek 2006 maximum), scaled
       isotropically by hinge perimeter / NATIVE_P_REF (--scale perimeter). Thickness not scaled.
     - SHAPE: each column leaves the hinge inward, r(x) = rL + (r_hinge - rL)(1 - sin(pi x / 2)) over the axial depth
       D = max(--bend_min, --bend_ratio x |r_hinge - rL|), then runs along the device axis at rL. --bend_ratio < 1 = flatter, closed
       systolic-like sheet near the annular plane. Where the wall bulges in (septum) the column is pushed inward (t/2 + WALL_CLEAR from the
       wall, never closer than t/2 + MIN_GAP to the crimped frame (leaflet inside the room) or to the room skin (room < t)): no wall caps,
       so every leaflet keeps its full semilunar outline.
     - PLACEMENT: --place device -> rL = crimped device envelope (lam r0 + CRIMP_BULGE + room_new) + t/2 + gap (leaflets closed onto the
       crimped device); --place hook -> rL = middle of the anchor hook U at the root level (median over the anchors).
     - TRIM vs the anchors (final 02b pose, a priori): --trim local = each column stops CAP_MARGIN before an anchor arm/ball or the frame
       side of an inner leg (notches); --trim uniform = ONE height factor for all leaflets (idealised shape kept) set by the tightest
       column; --trim none = full literature heights (anchors ignored; wall caps kept).
     - MESH (structured): nodes every h along each column, neighbouring columns differ by <= 1 node (free-edge slope <= 45 deg), every
       column >= 2 nodes -> C3D8 hexes + one C3D6 wedge per free-edge step. C3D8 (full integration): no hourglass energy (strip test:
       C3D6 9.6 %, C3D8R enhanced 10.7 %, C3D8 0.0 % ALLAE/IE in bending), solid faces carry the true thickness in general contact.
     - MATERIAL: neo-Hookean C10 = 17.4 kPa (matrix term of Cai 2019 M1; fibre term off, see C10_LEAF), nu 0.475.
  3. CONTACT: step 1 (CRIMP_ANCHORS) leaflets in NO pair. From step 2 (RELEASE, inherited by HOLD): leaflets vs room skin, outer + inner
     frame, anchor skins, balls, wall (hinge strip excluded), self-contact; hard, frictionless; penalty x --penalty on these pairs only
     (*CONTACT CONTROLS ASSIGNMENT, TYPE=SCALE PENALTY). --anchor_contact no_inner_leg: the inner-leg facets (root -> hook bottom, the
     segment running 0.4-0.9 mm outside the frame struts) are left out of leaflet contact, so a closed leaflet is not pinched in that slot.
  4. MASS SCALING: LEAF added to VV_PART. OUTPUT: LEAF energies, S/LE, LEAF_S contact force (CFN, CAREA).
Usage: python 03l_native_inp.py --id SYN_0001 --level L3 --tag cen_hard_ramp0.2_fbc_ctlc_lawFung --place device --trim none
       --bend_ratio 0.4 --bend_min 1.5 --anchor_contact no_inner_leg --suffix natsys
"""
import argparse, json, re
import numpy as np
import pyvista as pv
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
import fea_config as cfg

NAMES = ("SEPTAL", "POSTERIOR", "ANTERIOR")            # walk order from the anteroseptal commissure toward the IVC side
NATIVE_FRAC = dict(SEPTAL=0.36, POSTERIOR=0.25, ANTERIOR=0.39)          # base / annulus perimeter (Sukumaran 2019: 42.4 / 28.6 / 46.0 of 116.6 mm)
NATIVE_H_REF = dict(SEPTAL=16.95, POSTERIOR=16.97, ANTERIOR=20.51)       # mm, mean of Sukumaran 2019 (centre) and Skwarek 2006 (maximum) heights
NATIVE_P_REF = 132.0                                                    # mm, hinge perimeter of SYN_0001 (V&V reference heart: scale 1 = literature means)
C10_LEAF, NU_LEAF, RHO_LEAF, ALPHA_LEAF = 0.0174, 0.475, 1.0e-9, 50.0   # Cai 2019 M1 matrix c (anterior, kPa->MPa), Abaqus/Explicit default nu, wall density, damping as the anchors
# Cai et al. 2019 (Sci Rep 9:12753) M1 = HGO-type: c(I1-3) + a/(2b)(exp[b(I4-1)^2]-1); here the FIBRE TERM IS OFF (a = 0): the idealised sheet has no
# coaptation slack, so pushing it from rL to the wall stretches it circumferentially by up to ~1.37 (p95) and exp[b(I4-1)^2] reaches ~1e18 (unstable).
CRIMP_BULGE = 0.4                                       # mm: struts bulge beyond the crimp plates at crimp end (SYN_0001 44: 13.62 vs 13.27)
D_MIN, ANCHOR_CLEAR, WALL_CLEAR, CAP_MARGIN, V_EXCL, MIN_GAP = 4.0, 0.3, 0.3, 0.3, 1.0, 0.2   # mm
HOOK_IN = 0.5                                           # mm: hook placement, column radius <= hinge radius - HOOK_IN
N0 = 9100000                                            # first leaflet node / element label (deck max 8.6e6)


def cyl(P, o, n, e1):
    e2 = np.cross(n, e1); Q = np.atleast_2d(P) - o
    return np.hypot(Q @ e1, Q @ e2), np.degrees(np.arctan2(Q @ e2, Q @ e1)), Q @ n


def seg_dist(P, A, B):
    """distance of the points P (m,3) to the segments A-B (s,3): (m,)"""
    AB = B - A; L2 = np.maximum((AB * AB).sum(1), 1e-12); d = np.full(len(P), np.inf)
    for a, ab, l2 in zip(A, AB, L2):
        t = np.clip(((P - a) @ ab) / l2, 0, 1); d = np.minimum(d, np.linalg.norm(P - a - np.outer(t, ab), axis=1))
    return d


def block(L, head):
    """(start, end) line indices of the data lines of the keyword line that starts with head"""
    i = next(k for k, l in enumerate(L) if l.replace(" ", "").upper().startswith(head.replace(" ", "").upper())); j = i + 1
    while j < len(L) and not L[j].startswith("*"):
        j += 1
    return i + 1, j

def zipper(a, b, X):
    """triangles between two node columns a, b (hinge -> free edge), shorter diagonal first (--mesh arch)"""
    T, i, j = [], 0, 0
    while i < len(a) - 1 or j < len(b) - 1:
        if i == len(a) - 1 or (j < len(b) - 1 and np.linalg.norm(X[a[i]] - X[b[j + 1]]) < np.linalg.norm(X[a[i + 1]] - X[b[j]])):
            T.append((a[i], b[j], b[j + 1])); j += 1
        else:
            T.append((a[i], b[j], a[i + 1])); i += 1
    return T

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default="SYN_0001"); ap.add_argument("--level", default="L3"); ap.add_argument("--tag", required=True)
    ap.add_argument("--t", type=float, default=0.5, help="leaflet thickness (mm)")
    ap.add_argument("--h", type=float, default=0.5, help="leaflet element size (mm)")
    ap.add_argument("--room", type=float, default=None, help="room-skin offset (mm); default = the FROZEN value (1.0): the room skin keeps holding the "
                    "anchor arms and balls 1 mm off the frame and pushing the wall exactly as in the frozen run, and the leaflet (t < room) lives INSIDE "
                    "that room (no leaflet - room-skin pair). room < t: the 1st-trial behaviour (skin moved inward, leaflet - room-skin pair on)")
    ap.add_argument("--gap", type=float, default=1.0, help="clearance leaflet surface -> crimped device envelope (mm)")
    ap.add_argument("--scale", default="perimeter", choices=("perimeter", "none"), help="isotropic height scaling by hinge perimeter / NATIVE_P_REF")
    ap.add_argument("--place", default="hook", choices=("hook", "device"), help="hook: leaflets hang inside the anchor hooks (between inner leg and outer arm, "
                    "anchors grasp the leaflets first); device: around the crimped device (rL = envelope + t/2 + gap)")
    ap.add_argument("--penalty", type=float, default=10.0, help="penalty scale factor of the leaflet contact pairs only (general contact SCALE FACTORS); 1 = Abaqus default")
    ap.add_argument("--mesh", default="grid", choices=("grid", "arch"), help="grid: structured columns, neighbouring columns differ by <= 1 node (free-edge slope <= 45 deg; C3D8 + C3D6; "
                    "the semilunar arch becomes a tent). arch: nodes every h on each column up to the EXACT free-edge height, triangle strips between the columns (smooth "
                    "semilunar arch; C3D6 wedges only, as the first trial)")
    ap.add_argument("--trim", default="local", choices=("local", "uniform", "none"), help="free edge vs the anchors: local = each column stops before "
                    "an anchor (notches); uniform = ONE height factor for all three leaflets (idealised shape kept) so that no column reaches an anchor; "
                    "none = full literature heights, anchors ignored (wall caps kept)")
    ap.add_argument("--bend_ratio", type=float, default=1.0, help="axial depth of the hinge bend / radial travel (1 = 45 deg; < 1 = flatter, "
                    "closed systolic-like leaflet near the annular plane)")
    ap.add_argument("--bend_min", type=float, default=D_MIN, help="minimum axial depth of the hinge bend (mm)")
    ap.add_argument("--anchor_contact", default="all", choices=("all", "no_inner_leg"), help="no_inner_leg: the anchor-skin facets of the INNER LEG "
                    "(root on the frame -> hook bottom) are left out of leaflet contact: that segment runs 0.4-0.9 mm outside the frame struts, a slot "
                    "no leaflet can enter in the real device; the leaflet may pass it and is captured by the hook bottom, outer arm and ball")
    ap.add_argument("--suffix", default="nathex")
    a = ap.parse_args()
    run = cfg.RUNS / a.id; name = f"{a.id}_{a.level}_{a.tag}"; dep = run / f"deploy_{a.level}_{a.tag}"
    info = json.loads((dep / f"{name}_info.json").read_text()); fb = info["forcebc"]
    L = (dep / f"{name}.inp").read_text().splitlines()
    T = np.array(json.loads((run / fb["device_full"] / "device_full.json").read_text())["device_to_world"])
    Rt = T[:3, :3] / np.cbrt(np.linalg.det(T[:3, :3])); n_ax, e1 = Rt[:, 2], Rt[:, 0]; e2 = np.cross(n_ax, e1); o = T[:3, 3]  # n_ax: RA -> RV
    t, h = a.t, a.h

    # ---- inner wall surface (corner triangles) + annulus line
    g = pv.read(run / "mesh" / f"{a.id}_wall_{a.level}.vtu"); mp = np.load(run / "mesh" / f"{a.id}_wall_{a.level}_map.npz"); cn = mp["coarse_nodes"]
    sf = g.extract_surface(); oid = np.asarray(sf.point_data["vtkOriginalPointIds"]); F = sf.faces.reshape(-1, 4)[:, 1:]
    inner = np.zeros(g.n_points, bool); inner[cn] = True; F = F[inner[oid[F]].all(1)]
    wall = pv.PolyData(np.asarray(sf.points), np.c_[np.full(len(F), 3), F].ravel()).clean()
    Pa = np.asarray(g.points)[cn[np.asarray(g.point_data["tv_annulus"])[cn] == 1]]
    ra, tha, za = cyl(Pa, o, n_ax, e1); nb = 120; b = ((tha + 180) / 360 * nb).astype(int) % nb; tc = -180 + (np.arange(nb) + 0.5) * 360 / nb
    RZ = np.full((nb, 2), np.nan)
    for i in np.unique(b):
        RZ[i] = [ra[b == i].mean(), za[b == i].mean()]
    ok = ~np.isnan(RZ[:, 0]); RZ = np.c_[[np.interp(tc, np.r_[tc[ok] - 360, tc[ok], tc[ok] + 360], np.r_[RZ[ok, k], RZ[ok, k], RZ[ok, k]]) for k in (0, 1)]].T
    RZ = gaussian_filter1d(RZ, 1.0, axis=0, mode="wrap"); thd = np.linspace(-180, 180, 3600, endpoint=False)
    rr, zz = (np.interp(thd, np.r_[tc - 360, tc, tc + 360], np.r_[RZ[:, k], RZ[:, k], RZ[:, k]]) for k in (0, 1))
    line = o + rr[:, None] * (np.cos(np.radians(thd))[:, None] * e1 + np.sin(np.radians(thd))[:, None] * e2) + zz[:, None] * n_ax
    _, line = wall.find_closest_cell(line, return_closest_point=True)
    s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[line, line[:1]], axis=0), axis=1))]; per = s_[-1]; N = int(round(per / h))
    sq = np.linspace(0, per, N, endpoint=False); A = np.c_[[np.interp(sq, s_, np.r_[line[:, k], line[:1, k]]) for k in range(3)]].T
    _, A = wall.find_closest_cell(A, return_closest_point=True); rA, thA, zA = cyl(A, o, n_ax, e1)

    # ---- sectors from the anteroseptal commissure (RVOT direction), walking toward the IVC side
    OJ = json.loads((cfg.HEARTS.parent / "openings" / f"{a.id}.json").read_text())
    th_AS, th_IVC = (float(cyl(np.array(OJ[k]["centre_mm"]), o, n_ax, e1)[1][0]) for k in ("RVOT", "IVC"))
    sgn = 1.0 if (th_IVC - th_AS) % 360 < 180 else -1.0
    if sgn < 0:
        A, rA, thA, zA = A[::-1], rA[::-1], thA[::-1], zA[::-1]
    k0 = int(np.argmin(np.abs((thA - th_AS + 180) % 360 - 180))); A, rA, thA, zA = (np.roll(v, -k0, 0) for v in (A, rA, thA, zA))
    sc = per / NATIVE_P_REF if a.scale == "perimeter" else 1.0; H = {k: NATIVE_H_REF[k] * sc for k in NAMES}
    jb = [int(round(c * N)) for c in np.r_[0, np.cumsum([NATIVE_FRAC[k] for k in NAMES])]]; hs = np.zeros(N); sector = np.zeros(N, int)
    for k, nm in enumerate(NAMES):
        j = np.arange(jb[k], jb[k + 1]); u = (j - jb[k]) / (jb[k + 1] - jb[k]); hs[j] = H[nm] * np.sqrt(np.clip(1 - (2 * u - 1) ** 2, 0, None)); sector[j] = k

    # ---- column profiles (hinge -> inward bend -> along the axis at rL)
    room_old=float(fb.get("room_mm", cfg.NATIVE_LEAFLET_THICKNESS)); a.room=room_old if a.room is None else a.room; in_room=a.room >= t
    r0, lam = float(fb["r0_plates"]), float(fb["lam"]); r_env = lam * r0 + CRIMP_BULGE + a.room; rL = r_env + t / 2 + a.gap   # crimped device envelope
    ab = run / fb["device_full"] / "anchors_beam.npz"; arms = ab.exists()                # final anchor pose of 02b (beam centrelines + balls)
    if arms:
        Z_ = np.load(ab); nA = int(Z_["n"]); arm_r, ball_r = float(Z_["arm_r"]), float(Z_["ball_r"])
        SA = np.concatenate([Z_[f"C{k}"][:-1] for k in range(nA)]); SB = np.concatenate([Z_[f"C{k}"][1:] for k in range(nA)]); BC = np.array([Z_[f"B{k}"].mean(0) for k in range(nA)])
        LEG, rck = [], []                                                              # inner leg = root -> hook bottom (most ventricular node)
        for k in range(nA):
            rk, thk, zk = cyl(Z_[f"C{k}"], o, n_ax, e1); ib = int(np.argmax(zk)); LEG.append(np.c_[rk[:ib + 1], thk[:ib + 1], zk[:ib + 1]])
            zb = zk[0] + np.r_[0.0, 1.0, 2.0]; r_in = np.interp(zb, zk[:ib + 1], rk[:ib + 1]); r_out = np.interp(zb, zk[ib:][::-1], rk[ib:][::-1])
            rck.append(np.mean(0.5 * (r_in + r_out)))                                  # middle of the hook U at the root level
        LEG = np.concatenate(LEG); r_hook = float(np.median(rck)); w_leg = arm_r + t / 2 + ANCHOR_CLEAR
        if a.place == "hook":
            rL = r_hook                                                                # columns hang in the middle of the hooks
    dv = 0.05; Vs = np.arange(0, max(H.values()) + 2.0, dv); nv = len(Vs); xs = np.linspace(0, 1, 401); r_frame=lam*r0 + CRIMP_BULGE
    r_lo=(r_frame if in_room else r_env) + t/2 + MIN_GAP
    ct, st = np.cos(np.radians(thA)), np.sin(np.radians(thA)); ER = ct[:, None, None] * e1 + st[:, None, None] * e2
    wn = wall.compute_normals(auto_orient_normals=False, consistent_normals=True, point_normals=False, cell_normals=True)
    sd = lambda P_: np.asarray(pv.PolyData(P_.reshape(-1, 3)).compute_implicit_distance(wn)["implicit_distance"]).reshape(N, nv)
    far = Vs[None, :] > V_EXCL; need = t / 2 + WALL_CLEAR; base = np.minimum(rL, rA - HOOK_IN) if a.place == "hook" else np.full(N, rL)

    def columns(rLc):                                                                  # idealised column in its (r, z) half-plane, axis radius rLc per column
        RR_, ZZ_ = np.zeros((N, nv)), np.zeros((N, nv))
        for j in range(N):
            Dj = max(a.bend_min, a.bend_ratio * abs(rA[j] - rLc[j])); rP = np.r_[rLc[j] + (rA[j] - rLc[j]) * (1 - np.sin(np.pi * xs / 2)), np.full(200, rLc[j])]
            zP = np.r_[zA[j] + Dj * xs, zA[j] + Dj + np.linspace(0, Vs[-1] + 5, 201)[1:]]
            sP = np.r_[0, np.cumsum(np.hypot(np.diff(rP), np.diff(zP)))]; RR_[j], ZZ_[j] = np.interp(Vs, sP, rP), np.interp(Vs, sP, zP)
        return RR_, ZZ_
    # pass 1: per column the largest axis radius (<= base) whose path stays on the blood side of the wall with t/2 + WALL_CLEAR
    #         (the septum bulges in below the annulus: the column must start inward early, not cross the wall)
    rLc = np.full(N, np.nan); live = Vs[None, :] <= np.maximum(hs, 1.0)[:, None]
    for c in np.arange(base.max(), r_lo - 1e-6, -0.25):
        RR, ZZ = columns(np.minimum(base, c)); d = sd(o + RR[..., None] * ER + ZZ[..., None] * n_ax); s0 = np.sign(d[:, int(np.searchsorted(Vs, V_EXCL))])
        ok = (((np.sign(d) == s0[:, None]) & (np.abs(d) >= need)) | ~(far & live)).all(1); rLc[np.isnan(rLc) & ok] = np.minimum(base, c)[np.isnan(rLc) & ok]
        if not np.isnan(rLc).any():
            break
    rLc[np.isnan(rLc)] = r_lo; rLc = np.minimum(rLc, gaussian_filter1d(minimum_filter1d(rLc, 7, mode="wrap"), 2.0, mode="wrap"))   # no jumps between columns
    RR, ZZ = columns(rLc)
    mk = lambda: o + RR[..., None] * ER + ZZ[..., None] * n_ax
    wd = lambda P_: np.abs(sd(P_))
    PATH = mk()
    for it in range(3):                                                                # pass 2: follow the wall where it bulges in (septum): push inward, not below r_lo
        Dw = np.where(far, np.clip(need + 0.05 - wd(PATH), 0, None), 0.0)
        if not Dw.any():
            break
        Ds = np.maximum(Dw, gaussian_filter1d(gaussian_filter1d(Dw, 2.0, axis=0, mode="wrap"), 0.5 / dv, axis=1))
        RR = np.maximum(r_lo, RR - Ds); PATH = mk()
    PATH[:, 0] = A; dW = np.where(far, wd(PATH), np.inf); cap = np.full(N, np.inf); capA = np.full(N, np.inf); why = np.array([""] * N, dtype=object)
    for j in range(N):                                                                 # pass 3: caps (no room left at the wall, anchor arms / balls)
        if hs[j] <= 0:
            continue
        m = Vs <= hs[j]; bad = dW[j][m] < need - 0.02
        if bad.any():
            cap[j] = max(V_EXCL, Vs[m][np.argmax(bad)] - CAP_MARGIN); why[j] = "wall"
        if arms:
            path = PATH[j][m]; da = seg_dist(path, SA, SB) - arm_r; db = np.linalg.norm(path[:, None] - BC[None], axis=2).min(1) - ball_r
            hit = (da < t / 2 + ANCHOR_CLEAR) | (db < t / 2 + ANCHOR_CLEAR)
            rp, tp, zp = cyl(path, o, n_ax, e1); dth = np.radians((tp[:, None] - LEG[None, :, 1] + 180) % 360 - 180)
            hit |= ((np.abs(dth) * rp[:, None] < w_leg) & (np.abs(zp[:, None] - LEG[None, :, 2]) < w_leg) & (rp[:, None] < LEG[None, :, 0] + w_leg)).any(1)  # never on the frame side of a leg
            if hit.any():
                capA[j] = max(0.0, Vs[m][np.argmax(hit)] - CAP_MARGIN)
                if capA[j] < cap[j] and a.trim == "local":
                    cap[j] = capA[j]; why[j] = "anchor"
    pushed = int((RR < rL - 1e-6).any(1).sum()); r_min_leaf = float(RR[hs > 0].min()); dmin = {}
    k_cut = 1.0
    if a.trim == "uniform":                                                            # one factor for all leaflets: the tightest column decides
        live_ = (hs > 0.5) & np.isfinite(capA); k_cut = float(min(1.0, (capA[live_] / hs[live_]).min())) if live_.any() else 1.0
    f = np.minimum(hs * k_cut, cap); ww = max(3, int(round(3.0 / h)))                         # free edge = semilunar capped, smoothed, never above
    fe = np.clip(np.minimum(f, gaussian_filter1d(minimum_filter1d(f, ww, mode="wrap"), ww / 3, mode="wrap")), 0, None); fe[hs <= 0] = 0.0
    capped = dict(anchor=int((why == "anchor").sum()), wall=int((why == "wall").sum()), trim=a.trim, uniform_height_factor=round(k_cut, 3),
                  columns_reaching_an_anchor_untrimmed=int(np.isfinite(capA).sum()))
    # STRUCTURED free edge: nodes exactly every h along each column; neighbouring columns differ by <= 1 node (free-edge slope <= 45 deg),
    # so the mid-surface is a quad grid (C3D8 hexes) with ONE triangle (C3D6 wedge) where the free edge steps: no slivers at notches / commissures
    nn = np.maximum(np.floor(fe / h + 1e-6).astype(int) + 1, 2)                        # nodes per column incl. the hinge node; >= 2: one h strip even at the
                                                                                       # commissures, so no hinge node is left without an element (NaN normal)
    for _ in range(2 if a.mesh =="grid" else 0):                                                                 # slope limit on a ring: n_j <= n_k + |j - k|
        for j in list(range(1, N)) + [0]:
            nn[j] = min(nn[j], nn[j - 1] + 1)
        for j in list(range(N - 2, -1, -1)) + [N - 1]:
            nn[j] = min(nn[j], nn[(j + 1) % N] + 1)
    cols, X, V, Jc = [], [], [], []
    for j in range(N):                                                                 # pass 4: nodes every h along each column
        if a.mesh=="grid":
            v=h*np.arange(nn[j])
        else:
             # arch: the last node sits exactly on the free edge
            hj = fe[j]; v = np.r_[np.arange(0, hj, h), hj] if hj > 1e-6 else np.r_[0.0]
            if len(v) > 2 and v[-1] - v[-2] < 0.3 * h:
                v = np.r_[v[:-2], v[-1]]
        Pj = np.c_[[np.interp(v, Vs, PATH[j][:, d]) for d in range(3)]].T; Pj[0] = A[j]
        cols.append(list(range(len(X), len(X) + len(Pj)))); X.extend(Pj); V.extend(v); Jc.extend([j] * len(v))
    if (why != "").any():
        print("  capped columns (j, sector, theta, r_hinge, z_hinge, semilunar h, cap, reason):")
        for j in np.where(why != "")[0]:
            print(f"    {j:4d} {NAMES[sector[j]][:3]} {thA[j]:7.1f} {rA[j]:6.2f} {zA[j]:6.2f} {hs[j]:6.2f} {cap[j]:6.2f} {why[j]}")
    X, V, Jc = np.asarray(X), np.asarray(V), np.asarray(Jc)
    Quad, Tri = [], []
    if a.mesh=="grid":
        for j in range(N):
            ca, cb = cols[j], cols[(j + 1) % N]; m = min(len(ca), len(cb))
            Quad += [(ca[i], cb[i], cb[i + 1], ca[i + 1]) for i in range(m - 1)]
            if len(ca) > m:
                Tri.append((ca[m - 1], cb[m - 1], ca[m]))
            elif len(cb) > m:
                Tri.append((ca[m - 1], cb[m - 1], cb[m]))
    else:                                                                              # arch: triangle strips between neighbouring columns
        Tri = sum((zipper(cols[j], cols[(j + 1) % N], X) for j in range(N)), [])
    Quad, Tri = np.array(Quad, np.int64).reshape(-1, 4), np.array(Tri, np.int64).reshape(-1, 3)
    if a.mesh == "arch":                                                               # drop degenerate triangles
        Tri = Tri[(Tri[:, 0] != Tri[:, 1]) & (Tri[:, 1] != Tri[:, 2]) & (Tri[:, 0] != Tri[:, 2])]
        Tri = Tri[0.5 * np.linalg.norm(np.cross(X[Tri[:, 1]] - X[Tri[:, 0]], X[Tri[:, 2]] - X[Tri[:, 0]]), axis=1) > 1e-6]
    Fall = [tuple(q) for q in Quad] + [tuple(r) for r in Tri]                          # every face (corner lists)
    ang, edge, area = [], [], []
    for f_ in Fall:
        P_ = X[list(f_)]; k_ = len(f_); e_ = [P_[(i + 1) % k_] - P_[i] for i in range(k_)]; edge += [np.linalg.norm(x) for x in e_]
        ang += [np.degrees(np.arccos(np.clip(np.dot(-e_[i - 1], e_[i]) / np.linalg.norm(e_[i - 1]) / np.linalg.norm(e_[i]), -1, 1))) for i in range(k_)]
        area.append(0.5 * np.linalg.norm(np.cross(P_[2] - P_[0], P_[-1] - P_[1] if k_ == 4 else P_[1] - P_[0])))
    ang, edge, area = np.array(ang), np.array(edge), np.array(area)
    fsec = np.array([np.bincount(sector[Jc[list(f_)]], minlength=3).argmax() for f_ in Fall])
    hinge = np.array([c[0] for c in cols])
    # final clearances of every node (a priori: final anchor pose, undeformed wall, crimped envelope)
    if arms:
        dmin["anchor"] = float((seg_dist(X[V > 0], SA, SB) - arm_r).min()) - t / 2; dmin["ball"] = float((np.linalg.norm(X[V > 0][:, None] - BC[None], axis=2).min(1) - ball_r).min()) - t / 2
    mw = V > V_EXCL; dmin["wall"] = float(np.abs(np.asarray(pv.PolyData(X[mw]).compute_implicit_distance(wall)["implicit_distance"])).min()) - t / 2 if mw.any() else None
    dmin["crimped_envelope"]=float(cyl(X[V>0],o,n_ax,e1)[0].min() - (r_frame if in_room else r_env)) - t/2 #frame if inside the room

    # ---- room skin moved inward by room_old - room_new
    i0,i1=block(L,"*NODE, NSET=DSKIN_N")
    ids = np.array([int(l.split(",")[0]) for l in L[i0:i1]]); XS = np.array([[float(v) for v in l.split(",")[1:4]] for l in L[i0:i1]])
    e0, e1_ = block(L, "*ELEMENT,TYPE=SFM3D4R,ELSET=DSKIN"); Q = np.array([[int(v) for v in l.split(",")[1:5]] for l in L[e0:e1_]])
    pos = {v: k for k, v in enumerate(ids)}; Qi = np.vectorize(pos.get)(Q)
    sk = pv.PolyData(XS, np.c_[np.full(len(Qi), 4), Qi].ravel()).compute_normals(point_normals=True, cell_normals=False, auto_orient_normals=False, consistent_normals=True, split_vertices=False)
    nS = np.asarray(sk.point_data["Normals"]); out = ((XS - o) - np.outer((XS - o) @ n_ax, n_ax)); nS *= np.sign((nS * out).sum(1, keepdims=True) + 1e-12)
    XS2 = XS - (room_old - a.room) * nS
    L[i0:i1] = [f"{i}, {x:.6f}, {y:.6f}, {z:.6f}" for i, (x, y, z) in zip(ids, XS2)]

    # ---- leaflet solid layer: mid-surface +- t/2 along the (consistent) vertex normals -> one layer of C3D6 wedges
    #      (solid faces carry the true 0.7 mm in general contact; shells would be cut to 20-60 % of the 0.5 mm facet edge by Abaqus)
    tri_n = np.r_[Quad[:, [0, 1, 2]], Quad[:, [0, 2, 3]], Tri] if len(Tri) else np.r_[Quad[:, [0, 1, 2]], Quad[:, [0, 2, 3]]]   # triangulated copy for normals
    ms = pv.PolyData(X, np.c_[np.full(len(tri_n), 3), tri_n].ravel()).compute_normals(point_normals=True, cell_normals=True, consistent_normals=True,
                                                                                         auto_orient_normals=False, split_vertices=False)
    nP = np.asarray(ms.point_data["Normals"]); rad = lambda P_: (P_ - o) - np.outer((P_ - o) @ n_ax, n_ax)
    if (nP * rad(X)).sum() < 0:                                                        # +normal = away from the device axis (wall side)
        nP = -nP
    nP /= np.linalg.norm(nP, axis=1, keepdims=True)
    def orient(F_):                                                                    # corner order so that the face normal points along +nP (bottom -> top = positive volume)
        F_ = F_.copy()
        for i, f_ in enumerate(F_):
            P_ = X[f_]; nf = np.cross(P_[1] - P_[0], P_[-1] - P_[0])
            if nf @ nP[f_].sum(0) < 0:
                F_[i] = f_[::-1]
        return F_
    Quad = orient(Quad); Tri = orient(Tri) if len(Tri) else Tri
    assert np.isfinite(nP).all(), "leaflet normals contain NaN (node without an element)"
    Xb, Xt = X - t / 2 * nP, X + t / 2 * nP; nX = len(X)
    nid_b = N0 + 1 + np.arange(nX); nid_t = nid_b + nX; eidH = N0 + 1 + np.arange(len(Quad)); eidW = N0 + 1 + len(Quad) + np.arange(len(Tri))
    def hexvol(Q_):                                                                    # two wedges per hex (b0 b1 b2 | b0 b2 b3)
        return wedgevol(Q_[:, [0, 1, 2]]) + wedgevol(Q_[:, [0, 2, 3]])
    def wedgevol(T_):
        return np.einsum("ij,ij->i", np.cross(Xb[T_[:, 1]] - Xb[T_[:, 0]], Xb[T_[:, 2]] - Xb[T_[:, 0]]), Xt[T_].mean(1) - Xb[T_].mean(1)) / 2
    vol = np.r_[hexvol(Quad), wedgevol(Tri) if len(Tri) else np.zeros(0)]
    blk = ["** ---------------- NATIVE LEAFLETS (03l): one layer through t, C3D8 hexes (structured columns) + C3D6 wedges at free-edge steps, hinge tied to WALL_INNER, contact from RELEASE on",
           "*NODE, NSET=LEAF_N"] + [f"{i}, {x:.6f}, {y:.6f}, {z:.6f}" for i, (x, y, z) in zip(np.r_[nid_b, nid_t], np.r_[Xb, Xt])]
    if len(Quad):
        blk+=["*ELEMENT, TYPE=C3D8, ELSET=LEAF"] + [f"{e}, " + ", ".join(str(x) for x in np.r_[nid_b[q], nid_t[q]]) for e, q in zip(eidH, Quad)]
    if len(Tri):
        blk += ["*ELEMENT, TYPE=C3D6, ELSET=LEAF"] + [f"{e}, " + ", ".join(str(x) for x in np.r_[nid_b[q], nid_t[q]]) for e, q in zip(eidW, Tri)]
    eid = np.r_[eidH, eidW]
    for k, nm in enumerate(NAMES):
        ek = eid[fsec == k]
        blk += [f"*ELSET, ELSET=LEAF_{nm}"] + [", ".join(map(str, ek[i:i + 16])) for i in range(0, len(ek), 16)]
    excl = np.array([(V[list(f_)] < V_EXCL).any() for f_ in Fall]); ec = eid[~excl]; hn = np.r_[nid_b[hinge], nid_t[hinge]]
    blk += ["*ELSET, ELSET=LEAFC"] + [", ".join(map(str, ec[i:i + 16])) for i in range(0, len(ec), 16)]
    blk += ["*NSET, NSET=LHINGE_N"] + [", ".join(map(str, hn[i:i + 16])) for i in range(0, len(hn), 16)]
    K_ = 2 * C10_LEAF * 2 * (1 + NU_LEAF) / (3 * (1 - 2 * NU_LEAF))                   # bulk modulus from mu = 2 C10 and nu
    blk += ["*SOLID SECTION, ELSET=LEAF, MATERIAL=NLEAF", ",", "*MATERIAL, NAME=NLEAF", "*DENSITY", f"{RHO_LEAF:g},",
            "*HYPERELASTIC, NEO HOOKE", f"{C10_LEAF:g}, {2 / K_:.6g}", "*DAMPING, ALPHA=" + f"{ALPHA_LEAF:g}",
            "*SURFACE, TYPE=NODE, NAME=LHINGE_SL", "LHINGE_N,", "*TIE, NAME=LHINGE, ADJUST=NO, POSITION TOLERANCE=1.0", "LHINGE_SL, WALL_INNER",
            "*SURFACE, TYPE=ELEMENT, NAME=LEAF_S", "LEAF,", "*SURFACE, TYPE=ELEMENT, NAME=LEAFC_S", "LEAFC,"]
    iv = next(k for k, l in enumerate(L) if l.replace(" ", "").upper().startswith("*ELSET,ELSET=VV_PART")); L[iv + 1] = L[iv + 1].rstrip().rstrip(",") + ", LEAF"
    L[iv:iv] = blk

    # ---- steps: contact pairs from RELEASE, outputs
    skin_note = "all anchor-skin facets"
    if a.anchor_contact == "no_inner_leg":                                             # inner-leg facets out of leaflet contact (beam index <= hook bottom)
        IDX = {}                                                                       # skin node -> (anchor, nearest beam node) in the deck (start) pose
        for k in range(nA):
            a0_, a1_ = block(L, f"*NODE,NSET=ANC{k}_N"); XA = np.array([[float(v) for v in l.split(",")[1:4]] for l in L[a0_:a1_]])
            ib = int(np.argmax(cyl(Z_[f"C{k}"], o, n_ax, e1)[2]))                     # hook bottom = most ventricular centreline node (final pose)
            for q, l in enumerate(L):
                if l.replace(" ", "").upper().startswith(f"*NODE,NSET=SKIN{k}_"):
                    j_ = q + 1
                    while j_ < len(L) and not L[j_].startswith("*"):
                        v = L[j_].split(","); x_ = np.array([float(x) for x in v[1:4]]); IDX[int(v[0])] = (k, int(np.argmin(np.linalg.norm(XA - x_, axis=1))), ib); j_ += 1
        sid, keep = [], []
        for k, l in enumerate(L):
            if l.replace(" ", "").upper().startswith("*ELEMENT,TYPE=SFM3D4R,ELSET=SKIN_E"):
                j_ = k + 1
                while j_ < len(L) and not L[j_].startswith("*"):
                    v = [int(x) for x in L[j_].split(",")]; ii = [IDX[i] for i in v[1:]]
                    sid.append(v[0]); keep.append(max(i[1] for i in ii) > ii[0][2]); j_ += 1   # any node beyond the hook bottom -> keep
        sid, keep = np.array(sid), np.array(keep); ks = sid[keep]
        blk_skin = ["*ELSET, ELSET=SKIN_LEAF"] + [", ".join(map(str, ks[i:i + 16])) for i in range(0, len(ks), 16)] + ["*SURFACE, TYPE=ELEMENT, NAME=SKIN_LEAF_S", "SKIN_LEAF, SPOS"]
        iv2 = next(k for k, l in enumerate(L) if l.replace(" ", "").upper().startswith("*ELSET,ELSET=VV_PART")); L[iv2:iv2] = blk_skin
        skin_note = f"{int((~keep).sum())} of {len(sid)} anchor-skin facets (inner legs: root -> hook bottom) left out of leaflet contact"
    pairs = ([] if in_room else ["LEAF_S, DSKIN_S"]) + ["LEAF_S, DCOUT_S", "LEAF_S, DCIN_S", "LEAF_S, " + ("SKIN_LEAF_S" if a.anchor_contact == "no_inner_leg" else "SKIN_SURF"),
             "LEAF_S, BALL_SURF", "LEAFC_S, WALL_INNER", "LEAF_S, LEAF_S"]
    out, step, extra = [], None, {}
    for k, l in enumerate(L):                                                          # one extra data block after an existing ANC_B / DSKIN_S output request
        u = l.replace(" ", "").upper()
        if u.startswith("*ELEMENTOUTPUT,ELSET=ANC_B"):
            extra[k + 1] = ["*ELEMENT OUTPUT, ELSET=LEAF", "S, LE"]
        elif u.startswith("*ENERGYOUTPUT,ELSET=ANC_B"):
            extra[k + 1] = ["*ENERGY OUTPUT, ELSET=LEAF", "ALLKE, ALLIE, ALLAE, ALLVD"]
        elif u.startswith("*CONTACTOUTPUT,SURFACE=DSKIN_S"):
            extra[k + 1] = ["*CONTACT OUTPUT, SURFACE=LEAF_S", "CFN, CAREA"]
    for k, l in enumerate(L):
        u = l.replace(" ", "").upper()
        if u.startswith("*STEP"):
            step = re.search(r"NAME=([A-Z_0-9]+)", u).group(1)
        if step == "RELEASE" and u.startswith("*CONTACTPROPERTYASSIGNMENT"):
            out += pairs
            if a.penalty != 1.0:                                                       # stiffer penalty for the soft leaflets only (device-wall pairs untouched)
                out += ["*CONTACT CONTROLS ASSIGNMENT, TYPE=SCALE PENALTY"] + [f"{p_}, {a.penalty:g}" for p_ in pairs]
        out.append(l); out += extra.get(k, [])
    tag2 = f"{a.tag}_{a.suffix}"; name2 = f"{a.id}_{a.level}_{tag2}"; d2 = run / f"deploy_{a.level}_{tag2}"; d2.mkdir(exist_ok=True)
    out[1] += f" + native leaflets (03l: t {t:g} mm, h {h:g} mm, room skin {room_old:g} -> {a.room:g} mm)"
    (d2 / f"{name2}.inp").write_text("\n".join(out) + "\n")

    # ---- info, preview, QC
    nat = dict(script="03l_native_inp.py", thickness_mm=t, element="C3D8 hexes + C3D6 wedges at free-edge steps (one layer)"if  a.mesh=="grid" else "C3D6 wedges (one layer, triangle strips between columns)",mesh=a.mesh, h_mm=h, n_mid_nodes=int(len(X)), n_elements=int(len(Quad) + len(Tri)), n_hex=int(len(Quad)), n_wedge_steps=int(len(Tri)), penalty_scale_leaflet_pairs=a.penalty, bend_ratio=a.bend_ratio, bend_min_mm=a.bend_min, anchor_contact=a.anchor_contact, node0=N0 + 1,
               names=list(NAMES), base_fraction=NATIVE_FRAC, H_ref_mm=NATIVE_H_REF, P_ref_mm=NATIVE_P_REF, scale=a.scale, scale_factor=round(sc, 4),
               H_mm={k: round(v, 2) for k, v in H.items()}, hinge_perimeter_mm=round(float(per), 2), base_mm={k: round(per * NATIVE_FRAC[k], 2) for k in NAMES},
               AS_deg=round(th_AS, 1), walk="AS->IVC " + ("+" if sgn > 0 else "-"), r_crimped_envelope_mm=round(r_env, 2), rL_mm=round(rL, 2), place=a.place, r_hook_mm=(round(r_hook, 2) if arms else None), lam=lam, r0_mm=round(r0, 2),
               material=dict(law="neo-Hookean = Cai 2019 M1 (HGO-type) matrix term, fibre term off", C10_MPa=C10_LEAF, nu=NU_LEAF, D1=round(2 / K_, 6), density=RHO_LEAF, alpha=ALPHA_LEAF, source="Cai et al. 2019 Sci Rep 9:12753 Table 9 (anterior mitral, from Gao 2014 / Wang 2013 human MV)"),
               room_skin_mm=dict(old=room_old, new=a.room), leaflet_inside_room=bool(in_room), contact_pairs_from_RELEASE=pairs, hinge_tie="LHINGE: hinge bottom + top nodes -> WALL_INNER, ADJUST=NO (translations; two nodes through t = built-in hinge)",
               columns_capped=capped, clearance_after_t2_mm={k: (round(v, 3) if v is not None else None) for k, v in dmin.items()},
               n_solid_nodes=int(2 * nX), element_volume_min_mm3=round(float(vol.min()), 5), elements_negative_volume=int((vol <= 0).sum()),
               min_angle_deg_min_p5=[round(float(ang.min()), 2), round(float(np.percentile(ang, 5)), 2)], edge_mm_p5_p50_max=[round(float(np.percentile(edge, q)), 3) for q in (5, 50, 100)],
               hinge_strip_excluded_from_wall_contact_mm=V_EXCL, area_mm2={nm: round(float(area[fsec == k].sum()), 1) for k, nm in enumerate(NAMES)})
    info2 = dict(info); info2.update(name=name2, tag=tag2, native=nat); info2["forcebc"] = dict(fb, room_mm=a.room)
    (d2 / f"{name2}_info.json").write_text(json.dumps(info2, indent=1))
    faces = np.r_[np.c_[np.full(len(Quad), 4), Quad].ravel(), np.c_[np.full(len(Tri), 3), Tri].ravel() if len(Tri) else np.zeros(0, int)]
    pd = pv.PolyData(X, faces); pd.point_data["v_mm"] = V; pd.point_data["sector"] = sector[Jc]
    cells = np.r_[np.c_[np.full(len(Quad), 8), Quad, Quad + nX].ravel(), np.c_[np.full(len(Tri), 6), Tri, Tri + nX].ravel() if len(Tri) else np.zeros(0, int)]
    ug = pv.UnstructuredGrid(cells, np.r_[np.full(len(Quad), pv.CellType.HEXAHEDRON, np.uint8), np.full(len(Tri), pv.CellType.WEDGE, np.uint8)], np.r_[Xb, Xt])
    ug.cell_data["abaqus_label"] = eid; ug.save(d2 / "native_leaflets_solid.vtu")
    pd.save(d2 / "native_leaflets.vtp"); sk.points = XS2; sk.save(d2 / "room_skin_moved.vtp"); (d2 / "native_qc.json").write_text(json.dumps(nat, indent=1))
    print(f"{name2}: hinge perimeter {per:.1f} mm, {N} columns; AS {th_AS:.1f} deg, IVC {th_IVC:.1f} deg, walk {'+' if sgn > 0 else '-'}; scale {sc:.3f} -> H " +
          ", ".join(f"{k} {v:.1f}" for k, v in H.items()) + f" mm; base " + ", ".join(f"{k} {per * NATIVE_FRAC[k]:.1f}" for k in NAMES) + " mm")
    print(f"  crimped envelope r {r_env:.2f} mm (lam {lam:.2f} x r0 {r0:.2f} + {CRIMP_BULGE} + room {a.room:g}); placement '{a.place}' -> leaflet column radius {rL:.2f} mm"
          + (f" (hook middle at the root level, median of {nA} anchors {r_hook:.2f})" if arms else ""))
    print(f"  leaflets: {2 * len(X):,} nodes, {len(Quad):,} C3D8 + {len(Tri):,} C3D6 (one layer, t {t:g} mm, h {h:g}; negative volumes {(vol <= 0).sum()}, min volume {vol.min():.4f} mm3); corner angle min {ang.min():.1f} / max {ang.max():.1f} deg (p1 {np.percentile(ang, 1):.1f}); penalty x{a.penalty:g}; edge p5/p50/max "
          f"{np.percentile(edge, 5):.2f}/{np.percentile(edge, 50):.2f}/{edge.max():.2f} mm; area " + ", ".join(f"{k} {v:.0f}" for k, v in nat["area_mm2"].items()) + " mm2")
    print(f"  columns pushed inward by a bulging wall: {pushed} (leaflet mid-surface r min {r_min_leaf:.2f} mm, floor {r_lo:.2f})")
    print(f"  trim '{a.trim}': height factor {k_cut:.3f} -> max H " + ", ".join(f"{k} {v * k_cut:.1f}" for k, v in H.items()) + f" mm; columns that would reach an anchor at full height: {int(np.isfinite(capA).sum())}")
    print(f"  columns capped: anchors {capped['anchor']}, wall {capped['wall']}; clearance at release start (surface, a priori): " +
          ", ".join(f"{k} {v:.2f}" for k, v in dmin.items() if v is not None) + " mm")
    print(f"  hinge bend: depth = max({a.bend_min:g}, {a.bend_ratio:g} x radial travel); anchor contact: {skin_note}")
    print(f"  leaflet {'INSIDE the room (no leaflet - room-skin pair; balls/arms stay on the room skin {:g} mm off the frame)'.format(a.room) if in_room else 'outside the room skin (leaflet - room-skin pair on)'}")
    print(f"  room skin {room_old:g} -> {a.room:g} mm (" + (f"{len(ids):,} nodes moved inward" if a.room < room_old else "unchanged = frozen") + f"); wrote {d2 / (name2 + '.inp')}")


if __name__ == "__main__":
    main()