"""
03s_fabric_inp.py - polymeric FABRIC (the 22f skirt sheets) as a kinematic leaflet barrier, on top of a 03p capture/pull-back deck.

Why: the frame is an open strut lattice; without its PET fabric the native leaflets slip between the struts into the frame during the
release (anterior leaflet in the full pull-back run). The real device is covered by fabric there.
What:
  FABRIC = the 22f sheets, same rules, built at t = 0 in the package frame and placed by device_to_world:
    SKIRT_OUTER  = 02e package skirt on the inner faces of the OUTER struts (skirt.npz Xs), every --h mm (room-skin grid)
    SKIRT_INNER  = inner faces of the INNER struts - t/2, full inner-frame height, same columns
    JOIN (atrial) = outer row 0 -> inner row 0;  JOIN_V (ventricular) = outer last row -> inner row at the same package z
    one SFM3D4R sheet (shared rows), *SURFACE SECTION with the PET areal mass (cfg.PET density x t), NO stiffness: no crimp/release mechanics.
    KINEMATICS = the room-skin rule of 03c: every fabric node = inverse-distance combination of its K_DRV nearest untied strut nodes of
    its own frame (*EQUATION; outer sheet + atrial join: outer-frame inner faces, inner sheet: inner-frame inner faces, ventricular join:
    both) -> the fabric follows crimp, capture, pull-back and release exactly like the frame ("prescribed by the frame").
    CONTACT = leaflets only: LEAF_S - DFAB_S in every step that has LEAF_S - DCIN_S (CAPTURE, PULLBACK, RELEASE; HOLD inherits);
    fabric - frame / wall / anchors / room skin: no pair (wall contact stays on the room skin).
Usage: python 03s_fabric_inp.py --id SYN_0001 --level L3 --tag <03p deck tag> [--suffix fab] [--h 1.0]
Writes runs/<id>/deploy_<level>_<tag>_<suffix>/<name>.inp + _info.json + fabric_t0.vtp (FEA_RUNS selects the runs tree).
"""

import argparse, json,shutil
import numpy as np
import pyvista as pv
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree 
import fea_config as cfg


K_DRV, NODE_CAP=4, 250_000 #drivers per fabric node (= room skin); and license upper ceiling


def block(L, i):                                                                       # data lines after keyword line i
    j = i + 1
    while j < len(L) and not L[j].startswith("*"):
        j += 1
    return j


def step(L, nm):                                                                       # first / last line of a step
    s = next(k for k, l in enumerate(L) if l.replace(" ", "").upper().startswith(f"*STEP,NAME={nm}"))
    return s, next(k for k in range(s, len(L)) if L[k].upper().startswith("*END STEP"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--level", default="L3"); ap.add_argument("--tag", required=True)
    ap.add_argument("--suffix", default="fab"); ap.add_argument("--h", type=float, default=1.0, help="fabric grid (mm); 1.0 = room-skin grid")
    a = ap.parse_args()
    run = cfg.RUNS / a.id; name = f"{a.id}_{a.level}_{a.tag}"; dep = run / f"deploy_{a.level}_{a.tag}"
    L = (dep / f"{name}.inp").read_text().splitlines(); info = json.loads((dep / f"{name}_info.json").read_text()); fb = info["forcebc"]; ids = fb["ids"]
    M = np.load(cfg.DEVICES / fb["device"] / f"{fb['mesh']}.npz"); SK = np.load(cfg.DEVICES / fb["device"] / "skirt.npz")
    T = np.array(json.loads((run / fb["device_full"] / "device_full.json").read_text())["device_to_world"]); world = lambda X: X @ T[:3, :3].T + T[:3, 3]

    # ---- fabric sheets in the package frame (22f rules, grid --h): rows of c columns
    Xs, tP = SK["Xs"], float(SK["t"]); nc = int(np.sum(np.abs(Xs[:, 2] - Xs[0, 2]) < 1e-6)); nr = len(Xs) // nc; st = max(1, int(round(a.h / float(SK["hs"]))))
    O = Xs.reshape(nr, nc, 3)[np.unique(np.r_[np.arange(0, nr, st), nr - 1])][:, ::st]; c = O.shape[1]; th = np.arctan2(O[0, :, 1], O[0, :, 0])
    fin = M["X"][M["i_fin"]]; zi, ri = fin[:, 2], np.hypot(fin[:, 0], fin[:, 1]); zb = np.arange(zi.min(), zi.max() + 1e-9, a.h)
    Rb = gaussian_filter1d(np.array([np.median(ri[np.abs(zi - z) < a.h]) for z in zb]), 1.0, mode="nearest") - tP / 2
    G = np.stack([np.c_[R * np.cos(th), R * np.sin(th), np.full(c, z)] for z, R in zip(zb, Rb)])
    nseg = lambda A, B: max(1, int(np.ceil(np.linalg.norm(A - B, axis=1).max() / a.h)))
    kv = int(np.argmin(np.abs(zb - O[-1, :, 2].mean()))); nj, nv = nseg(O[0], G[0]), nseg(O[-1], G[kv])
    J = np.array([O[0] + (G[0] - O[0]) * k / nj for k in range(1, nj)]).reshape(-1, c, 3)          # interior rows only (end rows shared)
    V = np.array([O[-1] + (G[kv] - O[-1]) * k / nv for k in range(1, nv)]).reshape(-1, c, 3)
    X = np.concatenate([O, G, J, V]).reshape(-1, 3); grp = np.repeat([0, 1, 2, 3], [len(O) * c, len(G) * c, len(J) * c, len(V) * c])
    row = lambda k: np.arange(k * c, (k + 1) * c); nO, nG, nJ = len(O), len(G), len(J)
    oi, gi = [row(k) for k in range(nO)], [row(nO + k) for k in range(nG)]
    ji, vi = [row(nO + nG + k) for k in range(nJ)], [row(nO + nG + nJ + k) for k in range(len(V))]
    chains = [oi, gi, [oi[0]] + ji + [gi[0]], [oi[-1]] + vi + [gi[kv]]]
    Q = np.array([(A[j], A[(j + 1) % c], B[(j + 1) % c], B[j]) for ch in chains for A, B in zip(ch[:-1], ch[1:]) for j in range(c)])

    # ---- kinematics: K_DRV nearest untied strut nodes of the own frame (inner faces), inverse-distance weights (03c room-skin rule)
    used = np.zeros(len(M["X"]), bool); used[M["H"].ravel()] = True; tied = np.zeros(len(M["X"]), bool)
    tied[np.concatenate([M[k] for k in ("o_seam0", "o_seamL", "i_seam0", "i_seamL", "i_top", "i_bot", "t_base") + tuple(f"o_{e}" for e in fb["outer_tied_ends"])])] = True
    pools = {0: M["o_fin"], 1: M["i_fin"], 2: M["o_fin"], 3: np.r_[M["o_fin"], M["i_fin"]]}
    Dj, Dw = np.zeros((len(X), K_DRV), int), np.zeros((len(X), K_DRV))
    for g, pool in pools.items():
        drv = np.unique(pool[used[pool] & ~tied[pool]]); d, j = cKDTree(M["X"][drv]).query(X[grp == g], K_DRV)
        w = 1.0 / np.maximum(d, 1e-3); Dw[grp == g] = w / w.sum(1, keepdims=True); Dj[grp == g] = drv[j]
    F, S0 = ids["F"], ids["S"]; Xw = world(X)
    chk = {F + v + 1 for v in np.unique(Dj)[:: max(1, len(np.unique(Dj)) // 300)]}; Xd, on = {}, False   # deck coordinates of a driver sample
    for l in L:
        if l.startswith("*"):
            on = l.replace(" ", "").upper().startswith("*NODE") and "OUTPUT" not in l.upper(); continue
        if on and int(l.split(",")[0]) in chk:
            Xd[int(l.split(",")[0])] = np.array([float(x) for x in l.split(",")[1:4]])
    dev = max(np.linalg.norm(Xd[n] - world(M["X"][n - F - 1])) for n in chk)
    assert len(Xd) == len(chk) and dev < 1e-3, f"frame nodes in the deck do not match the package placed by device_to_world (max {dev:.4f} mm)"
    n_deck = sum(block(L, i) - i - 1 for i, l in enumerate(L) if l.replace(" ", "").upper().startswith("*NODE") and "OUTPUT" not in l.upper())
    assert n_deck + len(X) <= NODE_CAP, f"{n_deck + len(X):,} nodes > licence cap {NODE_CAP:,}: use a coarser --h"

    # ---- fabric model data (nodes, surface elements with the PET areal mass, equations, contact surface)
    rho_a = cfg.PET["density"] * cfg.PET["t"]
    fab = ["*NODE, NSET=DFAB_N"] + [f"{S0 + i + 1}, {x:.6f}, {y:.6f}, {z:.6f}" for i, (x, y, z) in enumerate(Xw)]
    fab += ["*ELEMENT, TYPE=SFM3D4R, ELSET=DFAB"] + [f"{S0 + i + 1}, " + ", ".join(str(S0 + v + 1) for v in q) for i, q in enumerate(Q)]
    fab += [f"*SURFACE SECTION, ELSET=DFAB, DENSITY={rho_a:.4e}", "*EQUATION"]
    for i in range(len(X)):
        for dof in (1, 2, 3):
            t_ = [f"{F + Dj[i, k] + 1}, {dof}, {-Dw[i, k]:.6f}" for k in range(K_DRV)]
            fab += [str(K_DRV + 1), f"{S0 + i + 1}, {dof}, 1.0, " + ", ".join(t_[:2]), ", ".join(t_[2:])]
    fab += ["*SURFACE, TYPE=ELEMENT, NAME=DFAB_S", "DFAB,"]

    # ---- fabric pair wherever the leaflets meet the inner frame (CAPTURE, PULLBACK, RELEASE; HOLD inherits); fabric data before step 1
    L2 = []
    for l in L:
        L2 += [l, "LEAF_S, DFAB_S"] if l.replace(" ", "").upper() == "LEAF_S,DCIN_S" else [l]
    s1 = step(L2, "CRIMP_ANCHORS")[0]; n_pair = sum(l == "LEAF_S, DFAB_S" for l in L2)
    assert n_pair >= 2, "no leaflet - inner frame pair found: run 03s on a 03p deck"
    out = L2[:s1] + fab + L2[s1:]

    tag2 = f"{a.tag}_{a.suffix}"; name2 = f"{a.id}_{a.level}_{tag2}"; d2 = run / f"deploy_{a.level}_{tag2}"; d2.mkdir(exist_ok=True)
    (d2 / f"{name2}.inp").write_text("\n".join(out) + "\n")
    info["fabric"] = dict(script="03s_fabric_inp.py", h_mm=a.h, nodes=int(len(X)), quads=int(len(Q)), node_label0=S0 + 1, rows=dict(outer=nO, inner=nG, join_atrial=nJ + 2, join_ventricular=len(V) + 2),
                          columns=int(c), t_mm=tP, areal_mass_t_per_mm2=rho_a, drivers=f"{K_DRV} nearest untied strut nodes (inner faces) of the own frame, inverse-distance weights (03c room-skin rule)",
                          geometry="22f skirts: outer = 02e skirt on the outer-strut inner faces, inner = inner-strut inner faces - t/2, atrial + ventricular joins",
                          contact=f"LEAF_S - DFAB_S only ({n_pair} steps + HOLD inherits)", model_nodes=int(n_deck + len(X)))
    (d2 / f"{name2}_info.json").write_text(json.dumps(info, indent=1))
    for f in ("native_leaflets.vtp", "native_leaflets_solid.vtu", "native_qc.json", "room_skin_moved.vtp"):
        if (dep / f).exists():
            shutil.copy(dep / f, d2 / f)
    m = pv.PolyData(Xw, np.c_[np.full(len(Q), 4), Q].ravel()); m.point_data["sheet"] = grp; m.save(d2 / "fabric_t0.vtp")
    print(f"{name2}: fabric {len(X):,} nodes / {len(Q):,} SFM3D4R (outer {nO} rows, inner {nG}, atrial join {nJ + 2}, ventricular join {len(V) + 2}; {c} columns, "
          f"grid {a.h:g} mm), driver check {dev:.1e} mm, model nodes {n_deck + len(X):,} (cap {NODE_CAP:,}); LEAF_S - DFAB_S in {n_pair} steps; wrote {d2}")


if __name__ == "__main__":
    main()