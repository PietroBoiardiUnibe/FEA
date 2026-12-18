"""
03p_pullback_inp.py - CAPTURE + PULL-BACK deployment (clinical sequence) on top of a 03l capture-landing deck.

Clinical EVOQUE sequence: anchors opened in the ventricle UNDER the native leaflets -> device pulled back towards the atrium so the hooks engage the
leaflets -> frame released, anchors move outward with the frame carrying the leaflets. Steps written here:
  CRIMP_ANCHORS (0 -> full crimp: frame crimped as frozen; each anchor positioned so its hook sits under its own leaflet; leaflet contact OFF
                 because the expanded frame overlaps the leaflets at t = 0)
  CAPTURE       (full crimp -> end of the old crimp step: plates on their plateau, anchors keep opening at the capture depth; leaflet contact
                 with frame, wall and each other ON (0 leaflet nodes inside frame/wall at full crimp) -> the septal free edge cannot slip into the frame)
  PULLBACK      (crimped frame + plates + anchors translated atrially by the STOP travel x_stop (not to the frozen landing); leaflet-anchor contact ON)
  RELEASE       (frame released; anchor roots move back to their frozen pose relative to the device, i.e. frozen final pose + (x_stop - |d|) along d)
  HOLD          (unchanged)
Rules (per heart, from the geometry only):
  - pull-back d = DRP(frozen deck) - DRP(capture deck); checked to be a pure translation of the device at the end of the crimp.
  - Stop rule calibrated on pilot mean heart SYN_0001:  per engaged anchor, contact travel x_k = hook bottom - leaflet free edge (axial, undeformed
    leaflet at the anchor angle) - arm radius; x_stop = PHI-quantile of x_k (numpy linear), capped at |d|. Calibration target = pull-back travel
    of frame 16/50 of the full pull-back run (8.85 of 12.97 mm): "stop when about a third of the hooks have reached their leaflet"; the others
    engage while the frame opens. PHI = 0.33 with the 9 engaged anchors of SYN_0001 (x_stop 8.95 mm; PHI 0.36 gave 8.92 mm with 8 engaged).
  - ENGAGE offset per anchor (radial, delta_k): leaflet mid-surface radius at the anchor angle -> middle of the hook U (root level ... +2 mm),
    clipped to [lo_k, DMAX]: lo_k = back to the anchor's own pose at full crimp (the radial opening stops when the U sits under the free edge,
    never more closed than at full crimp, a pose the frozen chain already passes; the inner leg has no contact pair with frame or room skin, the
    room-skin pair SKINARM_SURF covers only the outer leg near the ball). Engaged = the leaflet fits in the U
    with CLEAR on both sides; otherwise BYPASS (delta 0, the leaflet lies on the frame side of that anchor, no capture): ALL its contact stays on, so the leaflet
    drapes around the leg when the frame pushes it outward (no pass-through).
  - every prescribed translation (anchor roots, crimp plates) gets its own TOTAL-TIME smooth-step amplitude: old history (+ delta_k for the
    roots) up to T, + d_stop over the pull-back, roots - delta_k over the release, plates' old history shifted by T_pull. DRP (axial hold) + d_stop.
  - DEBRIS: detached frame fragments (C3D8R components < NMAX_DEBRIS hexes whose nodes carry no set, tie, equation or BC) are removed from the
    deck: meshing leftovers that float free and only collect hourglass energy (SYN_0001: five 3-hex slivers, +361 mJ in the fabric run).
  - --leaf_elem SC6R: leaflets as continuum-shell wedges (same nodes and faces; 5 Simpson points through t) instead of one C3D6 layer, whose
    bending is carried largely by hourglass control (leaflet ALLAE/IE 30-40 %).
Usage: python 03p_pullback_inp.py --id SYN_0001 --level L3 --tag <capture deck tag with 03l leaflets> --ref_deck <frozen .inp> [--suffix stop] [--phi 0.33]
       [--leaf_elem C3D6|SC6R]
Writes runs/<id>/deploy_<level>_<tag>_<suffix>/<id>_<level>_<tag>_<suffix>.inp + _info.json (FEA_RUNS selects the runs tree).
"""
import argparse, json, shutil
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import fea_config as cfg

CRIMP_BULGE, CLEAR, DMAX = 0.4, 0.2, 5.0                                              # mm
PHI = 0.33                                                                              # stop rule: quantile of the hook contact travels (calibrated, SYN_0001)
NMAX_DEBRIS = 50                                                                        # frame components below this many hexes = detached meshing leftovers

def drop_debris(L):                                                                     # remove detached frame fragments; returns (lines, n hexes, n nodes)
    i = next(k for k, l in enumerate(L) if l.replace(" ", "").upper().startswith("*ELEMENT,TYPE=C3D8R")); j = block(L, i)
    E = np.array([[int(x) for x in l.split(",")] for l in L[i + 1:j]]); u, inv = np.unique(E[:, 1:], return_inverse=True)
    A = coo_matrix((np.ones(inv.size), (np.repeat(np.arange(len(E)), 8), inv.ravel())), shape=(len(E), len(u))).tocsr()
    nc, comp = connected_components(A @ A.T, directed=False); small = np.flatnonzero(np.bincount(comp) < NMAX_DEBRIS)
    used, key = set(), ""                                                               # node labels named in sets, equations, BCs
    for l in L:
        if l.startswith("*"):
            key = l.replace(" ", "").upper(); continue
        if key.startswith(("*NSET", "*EQUATION", "*BOUNDARY")) and "GENERATE" not in key:
            used.update(int(x) for x in l.split(",") if x.strip().isdigit())
    dead = [c for c in small if not used & set(E[comp == c, 1:].ravel().tolist())]
    de = set(E[np.isin(comp, dead), 0].tolist()); dn = set(E[np.isin(comp, dead), 1:].ravel().tolist()) - set(E[~np.isin(comp, dead), 1:].ravel().tolist())
    out, key = [], ""
    for l in L:
        if l.startswith("*"):
            key = l.replace(" ", "").upper(); out.append(l); continue
        v = [x.strip() for x in l.split(",")]
        if key.startswith("*ELEMENT,TYPE=C3D8R") and int(v[0]) in de or key.startswith("*NODE") and "OUTPUT" not in key and int(v[0]) in dn:
            continue
        if key.startswith("*ELSET") and "GENERATE" not in key and any(x.isdigit() and int(x) in de for x in v):
            v = [x for x in v if not (x.isdigit() and int(x) in de)]
            if not any(v):
                continue
            l = ", ".join(x for x in v if x)
        if key.startswith("*SURFACE") and "TYPE=NODE" not in key and v[0].isdigit() and int(v[0]) in de:
            continue
        out.append(l)
    return out, len(de), len(dn)

def anchor_nodes(L):                                                                    # per anchor: node labels root ... ball centre (03 blocks *NODE,NSET=ANC<k>_N)
    out = {}
    for i, l in enumerate(L):
        u = l.replace(" ", "").upper()
        if u.startswith("*NODE,NSET=ANC") and u.endswith("_N"):
            out[int(u[len("*NODE,NSET=ANC"):-2])] = [int(r.split(",")[0]) for r in L[i + 1:block(L, i)]]
    return [out[k] for k in sorted(out)]


def nodes(L, keep):                                                                    # coordinates of node labels with keep(label) True
    X, on = {}, False
    for l in L:
        if l.startswith("*"):
            on = l.replace(" ", "").upper().startswith("*NODE") and "OUTPUT" not in l.upper(); continue
        if on:
            v = l.split(",")
            if keep(int(v[0])):
                X[int(v[0])] = np.array([float(x) for x in v[1:4]])
    return X


def block(L, i):                                                                       # data lines after keyword line i
    j = i + 1
    while j < len(L) and not L[j].startswith("*"):
        j += 1
    return j


def amp(L, name):                                                                      # (time, value) points of a TOTAL-TIME amplitude
    i = next(k for k, l in enumerate(L) if l.replace(" ", "").upper().startswith(f"*AMPLITUDE,NAME={name.upper()},"))
    v = [float(x) for l in L[i + 1:block(L, i)] for x in l.split(",") if x.strip()]
    return np.array(v).reshape(-1, 2)


def step(L, nm):                                                                       # first / last line of a step
    s = next(k for k, l in enumerate(L) if l.replace(" ", "").upper().startswith(f"*STEP,NAME={nm}"))
    return s, next(k for k in range(s, len(L)) if L[k].upper().startswith("*END STEP"))


def crimp_bcs(L):                                                                      # prescribed translations / rotations of CRIMP_ANCHORS
    s1, e1 = step(L, "CRIMP_ANCHORS"); bcs, rot, drop = [], [], []                     # (node, dof, value, amplitude points)
    for i in range(s1, e1):
        u = L[i].replace(" ", "").upper()
        if u.startswith("*BOUNDARY,AMPLITUDE="):
            pts = amp(L, u.split("AMPLITUDE=")[1]); j = block(L, i); drop.append((i, j))
            for l in L[i + 1:j]:
                v = l.split(","); n, d1, d2, val = int(v[0]), int(v[1]), int(v[2]), float(v[3])
                for dof in range(d1, d2 + 1):
                    (bcs if dof <= 3 else rot).append((n, dof, val, pts))
    return s1, e1, bcs, rot, drop


def at_T(bcs, T):                                                                      # prescribed displacement of every node at time T
    U = {}
    for n, dof, val, pts in bcs:
        i = int(np.clip(np.searchsorted(pts[:, 0], T) - 1, 0, len(pts) - 2)); x = np.clip((T - pts[i, 0]) / (pts[i + 1, 0] - pts[i, 0]), 0.0, 1.0)
        U.setdefault(n, np.zeros(3))[dof - 1] = val * (pts[i, 1] + (pts[i + 1, 1] - pts[i, 1]) * x ** 3 * (10 - 15 * x + 6 * x ** 2))   # SMOOTH STEP
    return U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--level", default="L3"); ap.add_argument("--tag", required=True)
    ap.add_argument("--ref_deck", required=True, help="frozen-landing deck (.inp) of the same heart: target position of the pull-back")
    ap.add_argument("--suffix",default="stop"); ap.add_argument("--phi",type=float,default=PHI, help="stop-rule quantile of the hook contact travels")
    ap.add_argument("--t_pull", type=float, default=None, help="pull-back duration (s); default = CRIMP_ANCHORS duration (same quasi-static rate)")
    ap.add_argument("--leaf_elem", default="C3D6", choices=("C3D6", "SC6R"), help="leaflet element (SC6R = continuum-shell wedge, same mesh)")
    a = ap.parse_args()
    run = cfg.RUNS / a.id; name = f"{a.id}_{a.level}_{a.tag}"; dep = run / f"deploy_{a.level}_{a.tag}"
    L = (dep / f"{name}.inp").read_text().splitlines(); R = open(a.ref_deck).read().splitlines()
    info = json.loads((dep / f"{name}_info.json").read_text()); fb = info["forcebc"]; t = float(info["native"]["thickness_mm"])

    # ---- pull-back vector: end-of-crimp device position, frozen deck minus capture deck (pure translation)
    s1, e1, bcs, rot, drop = crimp_bcs(L); T = float(L[s1 + 2].split(",")[1]); Tp = a.t_pull or T
    s2, e2 = step(L, "RELEASE"); Tr = float(L[s2 + 2].split(",")[1])
    want = {8600001} | {b[0] for b in bcs}; Uc, Ur = at_T(bcs, T), at_T(crimp_bcs(R)[2], T)
    Xc = {n: x + Uc.get(n, 0) for n, x in nodes(L, lambda n: n in want).items()}; Xr = {n: x + Ur.get(n, 0) for n, x in nodes(R, lambda n: n in want).items()}
    d = Xr[8600001] - Xc[8600001]; dev = max(np.linalg.norm((Xr[n] - Xc[n]) - d) for n in want)
    assert dev < 1e-3, f"capture deck is not a pure translation of the reference deck (max deviation {dev:.4f} mm)"
    it = next(k for k, l in enumerate(L) if l.replace(" ", "").upper().startswith("*TRANSFORM,NSET=DRP"))
    tr = [float(x) for x in L[it + 1].split(",")]; ax = np.cross(tr[:3], tr[3:]); ax /= np.linalg.norm(ax)   # DRP local 3 = device axis (TYPE=R: a x b)
    dz = float(d @ ax); e3 = -ax if dz > 0 else ax                                     # e3 points ventricular (the pull-back goes atrial)
    c = Xc[8600001]; b1 = np.cross(e3, [1.0, 0, 0] if abs(e3[0]) < 0.9 else [0, 1.0, 0]); b1 /= np.linalg.norm(b1); b2 = np.cross(e3, b1)
    cyl = lambda P: (np.linalg.norm((P - c) - np.outer((P - c) @ e3, e3), axis=1), np.degrees(np.arctan2((P - c) @ b2, (P - c) @ b1)), (P - c) @ e3)

    # ---- engage offsets: anchor pose at the end of the crimp (rigid translation of the start pose by the root displacement)
    AN = anchor_nodes(L); nA = len(AN); ancset = {n for v in AN for n in v}           # anchor node count depends on the device size (44: 30, 48: 33)
    arm_r = float(next(L[k + 1] for k, l in enumerate(L) if l.replace(" ", "").upper().startswith("*BEAMSECTION,SECTION=CIRC,ELSET=ANC0_B")).split(",")[0])
    X0 = nodes(L, lambda n: n in ancset or n >= int(info["native"]["node0"]))
    LP = np.array([x for n, x in X0.items() if n >= int(info["native"]["node0"])]); rl, thl, zl = cyl(LP)
    r_frame = float(fb["lam"]) * float(fb["r0_plates"]) + CRIMP_BULGE; delta, rows = np.zeros(nA), []
    tc = float(fb["t_crimp"]); assert 0.0 < tc < T - 1e-6, f"full crimp {tc} not inside the crimp step (0, {T})"; Ut = at_T(bcs, tc)
    for k in range(nA):
        C = np.array([X0[n] for n in AN[k][:-1]]) + Uc[AN[k][0]]; r, th, z = cyl(C); b = int(np.argmax(z))   # beam without the ball centre
        zb = z[0] + np.r_[0.0, 1.0, 2.0]; r_in = np.interp(zb, z[:b + 1], r[:b + 1]); r_out = np.interp(zb, z[b:][::-1], r[b:][::-1])
        sec = (np.abs((thl - th[0] + 180) % 360 - 180) < 4.0); sec &= zl > (zl[sec].min() + 3.0 if sec.any() else 0)   # leaflet below the hinge bend
        if not sec.any():
            rows.append((k, th[0], np.nan, np.mean(0.5 * (r_in + r_out)), 0.0, np.nan, np.nan, "no leaflet")); continue
        r_leaf = float(np.median(rl[sec])); r_mid = float(np.mean(0.5 * (r_in + r_out)))
        lo = float(cyl((X0[AN[k][0]] + Ut[AN[k][0]])[None])[0][0] - r[0])               # back to the root radius at full crimp
        dk = float(np.clip(r_leaf - r_mid, lo, DMAX))
        fits = (r_in + dk + arm_r + CLEAR <= r_leaf - t / 2).all() and (r_leaf + t / 2 <= r_out + dk - arm_r - CLEAR).all()
        xk = float(z[b] - zl[sec].max() - arm_r)                                       # pull-back travel until the hook bottom touches the free edge
        delta[k] = dk if fits else 0.0; rows.append((k, th[0], r_leaf, r_mid, delta[k], xk, lo, "engaged" if fits else "BYPASS"))
    rad = [(lambda v: v / np.linalg.norm(v))((Xc[AN[k][0]] - c) - ((Xc[AN[k][0]] - c) @ e3) * e3) for k in range(nA)]
    off = {AN[k][0]: delta[k] * rad[k] for k in range(nA)}                              # root offset of the engage pose
    xs = [xk for *_, xk, lo_, s in rows if s == "engaged"]; dn = float(np.linalg.norm(d))
    x_stop = min(float(np.quantile(xs, a.phi)), dn) if xs else dn                      # STOP rule (no capturing anchor -> frozen landing)
    ds, dzs = d * x_stop / dn, dz * x_stop / dn                                        # pull-back actually applied
    # ---- amplitudes: one per prescribed translation (value 1.0 x amplitude in mm); DRP pull-back
    amps, newbc = [], ["*BOUNDARY"] + [f"{n}, {dof}, {dof}, {val:g}" for n, dof, val, _ in rot]
    for n, dof, val, pts in bcs:
        o = off.get(n, np.zeros(3))[dof - 1]; At = np.interp(T, pts[:, 0], pts[:, 1])
        p = [(tt, val * A + (o * A / At if o else 0.0)) for tt, A in pts if tt <= T + 1e-9]
        if p[-1][0] < T - 1e-9:
            p.append((T, val * At + o))
        p.append((T + Tp, val * At + o + ds[dof - 1])); later = [(tt + Tp, val * A + ds[dof - 1]) for tt, A in pts if tt > T + 1e-9]
        assert not (o and later), "an engaged root has amplitude points after the crimp"
        p += later if not o else [(T + Tp + Tr, val * At + ds[dof - 1])]                  # roots: back to the frozen pose over the release
        nm = f"PB_{n}_{dof}"; amps += [f"*AMPLITUDE, NAME={nm}, DEFINITION=SMOOTH STEP, TIME=TOTAL TIME"] + [f"{tt:.6f}, {v:.6f}" for tt, v in p]
        newbc += [f"*BOUNDARY, AMPLITUDE={nm}", f"{n}, {dof}, {dof}, 1."]
    amps += ["*AMPLITUDE, NAME=PB_DRP, DEFINITION=SMOOTH STEP, TIME=TOTAL TIME", f"{T:.6f}, 0.", f"{T + Tp:.6f}, 1."]

    byp=[ k for k,*_,s in rows if s== "BYPASS"] #leaflet on the frame side: no capture, ALL contact stays on (no pass-through)

    # ---- PULLBACK step = RELEASE header + leaflet contact (no room-skin pairs) + RELEASE outputs (no room-skin output)
    rel = L[s2:e2 + 1]; ic = next(k for k, l in enumerate(rel) if l.upper().startswith("*CONTACT INCLUSIONS")); jc = block(rel, ic)
    vm=[l for l in rel[3:ic -1] if l.upper().startswith("*VARIABLE MASS")]; pull=["*STEP, NAME=PULLBACK, NLGEOM=YES", "*DYNAMIC, EXPLICIT", f", {Tp:g}"] + vm
    tail, k = [], jc
    while k < len(rel):
        j = block(rel, k) if rel[k].startswith("*") else k + 1
        if not rel[k].replace(" ", "").upper().startswith("*CONTACTOUTPUT,SURFACE=DSKIN_S"):
            tail += rel[k:j]
        k = j
    inc = [l for l in rel[ic + 1:jc] if "DSKIN_S" not in l.upper()]                     # pull-back pairs: all but the room skin
    pull += ["*BOUNDARY, AMPLITUDE=PB_DRP", f"DRP, 3, 3, {dzs:.6f}"] + rel[ic - 1:ic + 1] + inc + tail

    # ---- CAPTURE step = second half of the crimp step (from full crimp): pull-back pairs minus the leaflet-anchor pairs
    cap = ["*STEP, NAME=CAPTURE, NLGEOM=YES", "*DYNAMIC, EXPLICIT", f", {T - tc:g}"] + vm + rel[ic - 1:ic + 1]
    cap += [l for l in inc if not (l.upper().startswith("LEAF") and "SURF" in l.upper())] + tail
    L[s1 + 2] = f", {tc:g}"                                                            # CRIMP_ANCHORS now ends at full crimp (TOTAL-TIME amplitudes unchanged)

    # ---- assemble
    out = L[:s1] + amps
    k = s1
    for i, j in drop:
        out += L[k:i]; k = j
    out += newbc + L[k:e1 + 1] + cap + pull + L[e1 + 1:]
    out, n_de, n_dn = drop_debris(out)                                                  # detached frame fragments
    if a.leaf_elem == "SC6R":                                                           # leaflets as continuum-shell wedges: same nodes, thickness 1-2-3 -> 4-5-6
        i = next(k for k, l in enumerate(out) if l.replace(" ", "").upper() == "*ELEMENT,TYPE=C3D6,ELSET=LEAF"); out[i] = "*ELEMENT, TYPE=SC6R, ELSET=LEAF"
        i = next(k for k, l in enumerate(out) if l.replace(" ", "").upper().startswith("*SOLIDSECTION,ELSET=LEAF,"))
        out[i:i + 2] = [out[i].replace("*SOLID SECTION", "*SHELL SECTION"), f"{t:g}, 5"]

    tag2 = f"{a.tag}_{a.suffix}"; name2 = f"{a.id}_{a.level}_{tag2}"; d2 = run / f"deploy_{a.level}_{tag2}"; d2.mkdir(exist_ok=True)
    (d2 / f"{name2}.inp").write_text("\n".join(out) + "\n")
    info["pullback"] = dict(script="03p_pullback_inp.py", ref_deck=str(a.ref_deck), d_mm=[round(float(x), 4) for x in d], d_norm_mm=round(float(np.linalg.norm(d)), 3),
                            d_axial_drp_mm=round(dz, 4), t_start=T, t_end=T + Tp, t_release_end=T + Tp + Tr, translation_check_mm=float(dev),
                            phi=a.phi, x_stop_mm=round(x_stop, 3), landing_vs_frozen_mm=round(x_stop - dn, 3), d_stop_mm=[round(float(x), 4) for x in ds],
                            steps=["CRIMP_ANCHORS", "CAPTURE", "PULLBACK", "RELEASE", "HOLD"], t_capture=[tc, T],
                            leaflet_contact_from="CAPTURE (full crimp): frame, wall, self; anchors from PULLBACK", clear_mm=CLEAR, r_frame_crimped_mm=round(r_frame, 3),
                            engage_bound="opening stops at the U under the free edge, never more closed than the anchor's own full-crimp pose",
                            debris_removed=dict(hexes=n_de, nodes=n_dn, nmax=NMAX_DEBRIS), leaf_elem=a.leaf_elem,
                            anchors=[dict(k=k, deg=round(float(th_), 1), r_leaflet=(None if np.isnan(rl_) else round(rl_, 2)), r_hook_mid=round(rm_, 2),
                                          delta_mm=round(float(dk_), 2), lo_mm=(None if np.isnan(lo_) else round(lo_, 2)),
                                          x_contact_mm=(None if np.isnan(xk_) else round(xk_, 2)), state=s_)
                                     for k, th_, rl_, rm_, dk_, xk_, lo_, s_ in rows])
    ph = info["time"]["phases"]; ph["capture"] = [tc, T]; ph["pullback"] = [T, T + Tp]; ph["release"] = [ph["release"][0] + Tp, ph["release"][1] + Tp]    # time axis of THIS deck
    ph["hold"] = [ph["hold"][0] + Tp, ph["hold"][1] + Tp]; info["time"]["total_s"] = ph["hold"][1]
    (d2 / f"{name2}_info.json").write_text(json.dumps(info, indent=1))
    for f in ("native_leaflets.vtp", "native_leaflets_solid.vtu", "native_qc.json", "room_skin_moved.vtp"):
        if (dep / f).exists():
            shutil.copy(dep / f, d2 / f)
    print(f"{name2}: frozen pull-back |d| {dn:.2f} mm (pure-translation check {dev:.1e} mm); STOP x_stop {x_stop:.2f} mm (phi {a.phi:g}) -> landing "
          f"{x_stop - dn:+.2f} mm along d vs frozen; CAPTURE {tc:g} -> {T:g} s, PULLBACK {T:g} -> {T + Tp:g} s, RELEASE/HOLD shifted by {Tp:g} s; crimped frame r {r_frame:.2f} mm")
    print(f"  debris removed: {n_de} hexes, {n_dn} nodes; leaflets {a.leaf_elem}")
    print("  anchor | angle deg | leaflet r | hook-middle r | engage offset (mm, - = inward) | limit = full-crimp pose (mm) | contact travel (mm) | state")
    for k, th_, rl_, rm_, dk_, xk_, lo_, s_ in rows:
        print(f"  A{k}     | {th_:8.1f}  | {rl_:8.2f}  | {rm_:8.2f}      | {dk_:+6.2f}                         | {lo_:+6.2f}                       | {xk_:6.2f}             | {s_}")
    print(f"  bypass anchors (no capture, contact kept on): {byp if byp else 'none'}; wrote {d2}")


if __name__ == "__main__":
    main()