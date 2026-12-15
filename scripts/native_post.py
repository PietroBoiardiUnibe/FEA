"""
Native leaflet layer (03l) in the post-processing: wedge geometry, element quality and the leaflet monitoring numbers.
Shared by 04f (mesh QC), 07f (credibility checks), 13f (ParaView) and 21f (report), so all four read the leaflets the same way.

The leaflets are a GEOMETRY layer (idealised, neo-Hookean, t 0.7 mm): no stress or strain is reported, only what decides whether the
contact is numerically sound and where the leaflets end up: wedge shape (inverted / crushed wedges), energies, contact area / force /
pressure on LEAF_S, the stable time increment (which element sets it) and the leaflet displacement.

Reads : <name>_results.npz (05f; node labels >= N0 are leaflet nodes, hist_LEAF_*, hist_*_LEAF_S, cpress / copen of the leaflet nodes),
        native_leaflets_solid.vtu (C3D6 wedges: bottom face = points 0..nX-1, top face = nX..2nX-1, point i has label N0 + i) and
        native_leaflets.vtp (mid surface: sector 0 / 1 / 2 = septal / posterior / anterior, v_mm = distance from the hinge), both
        written next to the deck by 03l; the solver log (.sta) for the stable increment.
"""
import re
import numpy as np
import pyvista as pv

N0=9_100_001 #firts leaflet node
SECTOR=("septal","posterior","anterior")
J_MIN=0.2 #wedge volume ratio V/V0 below this means a nearly crushed wedge (same gate as wall tets)
STA_ROW = re.compile(r"\s+\d+\s+[\d.E+-]+\s+([\d.E+-]+)\s+\d\d:\d\d:\d\d\s+([\d.E+-]+)\s+(\d+)\s")

def present(Z,info):
    return "native" in info and bool((Z["labels"]>=N0).any())

def load(dep,name,Z):
    """wedge connectivity (local point ids), result rows of the leaflet points, sector + distance from the hinge per wedge"""
    S,M=pv.read(dep / "native_leaflets_solid.vtu"), pv.read(dep / "native_leaflets.vtp")
    W=S.cells.reshape(-1,7)[:,1:]
    return dict(W=W,rows=np.searchsorted(Z["labels"], N0 + np.arange(S.n_points)),P0=np.array(S.points,float),sector=np.asarray(M.point_data["sector"])[W[:, 0]], v_mm=np.asarray(M.point_data["v_mm"])[W[:, :3]].mean(1))

def volume(P,W):
    """signed volume mm3 of every wedge: area vector of the bottom face x mean bottom-to-top vector (> 0 = not inverted)"""
    b, t = P[W[:, :3]], P[W[:, 3:]]
    return np.einsum("ij,ij->i", np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]), t.mean(1) - b.mean(1)) / 2

def triangle(P,W):
    """bottom-face triangle of every wedge: smallest angle (deg) and longest / shortest edge"""
    a, b, c = (P[W[:, i]] for i in range(3)); e = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], 1)
    ang = lambda x, y, z: np.degrees(np.arccos(np.clip((x**2 + y**2 - z**2) / (2 * x * y), -1, 1)))
    return np.stack([ang(e[:, 0], e[:, 2], e[:, 1]), ang(e[:, 0], e[:, 1], e[:, 2]), ang(e[:, 1], e[:, 2], e[:, 0])], 1).min(1), e.max(1) / e.min(1)

def sta_increments(dep,name):
    """total time, stable increment, critical element label of every row of the Abaqus/EXplicit .sta file"""
    p = dep / f"{name}.sta"
    rows = [(float(m[1]), float(m[2]), int(m[3])) for m in map(STA_ROW.match, p.read_text(errors="ignore").splitlines()) if m] if p.exists() else []
    return np.array(rows).reshape(-1, 3)

def frames(Z, g):
    """per output frame: wedge volume ratio min / p1, number of inverted wedges, wedges with ratio < J_MIN, leaflet |U| max"""
    V0 = volume(g["P0"], g["W"]); out = []
    for k in range(len(Z["times"])):
        U = Z["U"][k][g["rows"]].astype(float); V = volume(g["P0"] + U, g["W"]); r = V / V0
        out.append((r.min(), np.percentile(r, 1), int((V <= 0).sum()), int((r < J_MIN).sum()), np.linalg.norm(U, axis=1).max()))
    return np.array(out)

def series(Z, dep, name, g):
    """time series for the 21f report: name -> (t, y)"""
    t = Z["times"]; F = frames(Z, g); S = dict(LEAF_Jmin=(t, F[:, 0]), LEAF_inv=(t, F[:, 2]), LEAF_crush=(t, F[:, 3]), LEAF_U=(t, F[:, 4]))
    for k, nm in (("ALLIE", "IE_LEAF"), ("ALLKE", "LEAF_KE"), ("ALLAE", "LEAF_AE"), ("ALLVD", "LEAF_VD")):
        if f"hist_LEAF_{k}" in Z.files:
            h = Z[f"hist_LEAF_{k}"]; S[nm] = (h[:, 0], h[:, 1])
    for k, nm in (("CAREA_LEAF_S", "CA_leaf"), ("CFNM_LEAF_S", "F_leaf")):
        if f"hist_{k}" in Z.files:
            h = Z[f"hist_{k}"]; S[nm] = (h[:, 0], h[:, 1])
    if "cpress" in Z.files:
        m = Z["cpress_labels"] >= N0; P = 1000 * Z["cpress"][:, m]
        S["cp_leaf_p99"] = (t, np.array([np.percentile(p[p > 0], 99) if (p > 0).any() else 0 for p in P])); S["cp_leaf_max"] = (t, P.max(1))
    if "hist_LEAF_ALLIE" in Z.files and "hist_LEAF_ALLKE" in Z.files:
        ke, ie = Z["hist_LEAF_ALLKE"], Z["hist_LEAF_ALLIE"]; m = ie[:, 1] > 0.05 * ie[:, 1].max(); S["KEIE_LEAF"] = (ie[m, 0], 100 * np.interp(ie[m, 0], ke[:, 0], ke[:, 1]) / ie[m, 1])
        if "hist_LEAF_ALLAE" in Z.files:
            ae = Z["hist_LEAF_ALLAE"]; S["AEIE_LEAF"] = (ie[m, 0], 100 * np.interp(ie[m, 0], ae[:, 0], ae[:, 1]) / ie[m, 1])
    return S

def monitor(Z, dep, name, g, release_start):
    """the numbers for the 07f rows"""
    t = Z["times"]; F = frames(Z, g); inc = sta_increments(dep, name); M = dict(frames=F)
    M["inverted_peak"], M["inverted_end"] = int(F[:, 2].max()), int(F[-1, 2]); M["J_min_end"], M["J_p1_end"] = float(F[-1, 0]), float(F[-1, 1]); M["J_min_run"] = float(F[:, 0].min())
    M["crushed_end"], M["U_max_end"] = int(F[-1, 3]), float(F[-1, 4])
    if len(inc):
        dt, ce = inc[:, 1], inc[:, 2].astype(int); i = int(dt.argmin()); lc = ce >= N0; post = inc[:, 0] >= release_start
        M.update(dt_start=float(dt[0]), dt_min=float(dt[i]), dt_min_t=float(inc[i, 0]), dt_min_elem=int(ce[i]), dt_min_leaf=bool(lc[i]),
                 leaf_share=float(100 * lc[post].mean()) if post.any() else 0.0, dt_post_min=float(dt[post].min()) if post.any() else float("nan"))
    if "cpress" in Z.files:
        m = Z["cpress_labels"] >= N0; P = 1000 * Z["cpress"][:, m]; pe = P[-1]
        M["cp_p99_end"] = float(np.percentile(pe[pe > 0], 99)) if (pe > 0).any() else 0.0; M["cp_max_end"] = float(pe.max()); M["cp_max_run"] = float(P.max())
    if "copen" in Z.files:
        m = Z["copen_labels"] >= N0
        if m.any():
            M["pen_leaf_run"] = float(max(0.0, -Z["copen"][:, m].min()))
    return M


