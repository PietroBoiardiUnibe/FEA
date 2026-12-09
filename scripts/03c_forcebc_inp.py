"""
STAGE 1 --  Force-Controlled deployment input: Boxwell typology as seen in reference paper.
Plates crimp the device and superelastic nitinol ensures self expansion of solid frame.

Converts 03's full-device input (kept as <name>_03full.inp) into the force-BC input <name>.inp in the same run folder:
  FROZEN V&V PART (from 03, unchanged): wall L3 C3D10M + law + time scale s, graded normal supports, lids, anchors (B31 + skins + rigid balls,
    roots PRESCRIBED over the ramp = deployed first), contact property CPROP (hard, frictionless, default penalty), wall fixed mass scaling.
    The cuff expander is removed.
  DEVICE (cfg.DEVICES/<device>, package -> world by device_full.json 'device_to_world' = centroid axis + anchor-referenced landing):
    frame   C3D8R hexes (02d frame_hex.npz), Boxwell superelastic nitinol, T = T0 = 37 C, alpha NITI_ALPHA / s
    ties    chart seams (outer, inner), outer-frame end circles -> inner frame, tip bases -> frame (*TIE, ADJUST=NO)
    skirt   S4R PET shell (skirt.npz) tied to the inner faces of the outer struts (Bressloff)
    skin    1 mm room skin SFM3D4R (skirt.npz), each node = inverse-distance combination of its 4 nearest UNTIED outer-face strut nodes
            (*EQUATION): the struts carry all device-wall contact; the skin is removed after the FEA (room for the native leaflets)
    plates  PLATES_N rigid R3D4 plates at frame r max + PLATE_GAP, reference nodes moved radially r0 -> lam r0 -> OPEN_LAMBDA r0
    DRP     delivery surrogate: paddle ends -> distributing coupling -> DRP in the device frame (*TRANSFORM): U3 + rotations held, U1-U2 FREE
  CONTACT general, hard, frictionless, default penalty (CPROP).
    step 1: device self-contact (plates-outer frame, plates-tips, outer self, inner self, outer-inner, skirt-inner, skirt self; elements within
            SELF_CONTACT_EXCL of tied zones excluded) + anchors-wall (anchor skins, balls)
    step 2-3: + room skin-wall, anchor arm skins-skin, balls-skin
  STEPS (smooth steps in TOTAL time, every duration x s): 1 CRIMP_ANCHORS (plates crimp in T_CRIMP x s while the anchors deploy over the ramp),
    2 RELEASE (ramp: plates open, the frame self-expands against wall + anchors), 3 HOLD (03 hold)
  MASS SCALING: V&V part fixed (03 DT, step 1); frame + skirt VARIABLE to DT_FRAME x s every MS_FREQUENCY increments.
  OUTPUT: U, RF, CSTRESS, CDISP, CFORCE (nodal contact forces -> radial force); WALL ESEDEN/EVOL/S/LE; frame S, LE, ELASE; skirt S, LE;
    EMSF (element mass-scaling factor: added mass per part) on wall, frame, skirt; ELASE (artificial energy per element) on wall + frame;
    anchors S, LE, SF; energies per part (WALL, ANC_B, DFRAME, DSKIRT); DRP U1-3 (in-plane self-centring); plate RF (crimp force);
    contact force + area on the skin and on the wall (CFN, CAREA); everything every 10th of a step (energies 1/100).
CRIMP (calibrated per DEVICE, verified per HEART): the crimp is heart independent (air crimp a0 = in-heart crimp of s2 within the paddle-BC
difference), so lam = CRIMP_LAMBDA_MAX for every heart. If the device folder holds crimped_skin_lam<lam>.npz (the crimped room skin in package
coordinates, written by 07f from the first run of this device), the per-angle start clearance to the wall and the final anchors is checked here
(< CRIMP_CLEAR -> stop: this heart needs a deeper crimp); 07f always verifies the ACTUAL clearance at the end of step 1.
Usage: python 03c_forcebc_inp.py --id SYN_0001 --level L3 --tag cen_hard_ramp0.2_fbc [--device replica_44] [--mesh frame_hex] [--lam 0.60]
(after 03 --full with the same tag; run_batch does both)

python 03c_forcebc_inp.py --air --device evoque_44_ct_lc --mesh frame_hex_h202nl3     -> runs/_device/<device>/air_<mesh>/<device>_<mesh>_air.inp
--air: DEVICE-LEVEL crimp + release in AIR (no heart, no anchors, no room skin; package frame = world): the same frame, ties, plates, delivery
       point, materials, contact law (hard, frictionless, default penalty), steps CRIMP / RELEASE / HOLD, mass scaling and hold as the in-heart
       input -> radial force curve (RRF / COF) and the strut-mesh study (18f, 19f, 20f, 20g)
"""
import argparse
import json
import shutil
import numpy as np
import vtk
from scipy.spatial import cKDTree 
from vtkmodules.util.numpy_support import vtk_to_numpy
import fea_config as cfg
import fea_device as fd

EXCESS_DTH,EXCESS_DZ=4.0, 0.75 # deg, mm angular/axial window of the per angle clearance check at start

def world(T,P):
    return np.asarray(P)@ T[:3,:3].T + T[:3,3]

def block(head,ids):
    ids=list(ids); return [head] + [", ".join(map(str, ids[i:i + 16])) for i in range(0, len(ids), 16)]


def frozen_vv(L,info):
    """03 full device input -> model lines without the expander, anchor root boundary lines, V&V fixed mass scaling DT"""
    i_exp=next(i for i, l in enumerate(L) if l.startswith("*NODE, NSET=EXP_N")); i_anc = next(i for i, l in enumerate(L) if l.startswith("*NODE,NSET=ANC0_N"))
    i_step=next(i for i,l in enumerate(L) if l.startswith("*STEP"))
    i_bc=next(i for i in range(i_step, len(L)) if L[i].startswith("*BOUNDARY, AMPLITUDE=RAMP"));  i_ct = next(i for i in range(i_bc, len(L)) if L[i].startswith("*CONTACT"))
    exp0 = str(info["expander_node0"] // 100000)
    anchor_bc = [l for l in L[i_bc + 1:i_ct] if l and not l.startswith(exp0)]
    assert anchor_bc and all(l.startswith("22") for l in anchor_bc), "unexpected boundary lines in the 03 step"
    model = L[:i_exp] + L[i_anc:i_step]
    k = next(i for i, l in enumerate(model) if l.replace(" ", "").startswith("*AMPLITUDE,NAME=RAMP"))
    model[k] = "*AMPLITUDE, NAME=RAMP, DEFINITION=SMOOTH STEP, TIME=TOTAL TIME"; model[k + 1] = f"0., 0., {float(info['time']['ramp_s']):g}, 1."
    dt_vv=float(next(l for l in L[i_step:i_bc] if l.startswith("*FIXED MASS SCALING")).split("DT=")[1].split(",")[0])
    return model, anchor_bc,dt_vv

def start_clearance(Xc,T,W,A):
    """Per crimped skin node: radial clearance(mm) to the wall W cells and final anchors A (points, radius) within +- 4 deg and +-0.75 mm (device frame)"""
    Ti = np.linalg.inv(T); P = world(Ti, W); Ap = world(Ti, A["pts"]); th = lambda Q: np.degrees(np.arctan2(Q[:, 1], Q[:, 0]))
    tk, rk = th(Xc), np.hypot(Xc[:, 0], Xc[:, 1]); out = np.full(len(Xc), np.inf)
    for t_, r_, z_ in ((th(P), np.hypot(P[:, 0], P[:, 1]), P[:, 2]), (th(Ap), np.hypot(Ap[:, 0], Ap[:, 1]) - A["r"], Ap[:, 2])):
        for i in range(len(Xc)):
            m = (np.abs((t_ - tk[i] + 180) % 360 - 180) < EXCESS_DTH) & (np.abs(z_ - Xc[i, 2]) < EXCESS_DZ)
            if m.any():
                out[i] = min(out[i], r_[m].min() - rk[i])
    return out


def count_nodes(lines):
    """Number of node definitions (data lines of every *NODE block) = what the licence node cap counts."""
    n, on = 0, False
    for l in lines:
        if l.startswith("*"):
            on = l.replace(" ", "").upper().startswith("*NODE,") or l.strip().upper() == "*NODE"
        elif on and l.strip():
            n += 1
    return n


def main():
    ap=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id",default="SYN_0001"); ap.add_argument("--level",default="L3");ap.add_argument("--tag",default="",help="in-heart run tag (not with --air)")
    ap.add_argument("--device",default=cfg.DEVICE);ap.add_argument("--mesh",default="frame_hex", help="02d mesh file stem in the device folder")
    ap.add_argument("--lam", type=float, default=cfg.CRIMP_LAMBDA_MAX, help="crimp ratio (device-calibrated; lower it only for a heart flagged by the clearance check)")
    ap.add_argument("--t_crimp",type=float,default=cfg.T_CRIMP);ap.add_argument("--dt_frame",type=float,default=cfg.DT_FRAME)
    ap.add_argument("--mu_wall",type=float,default=0.0, help="friction coefficient on the frame-wall pair only (DSKIN_S-WALL_INNER); 0 = frozen frictionless")
    ap.add_argument("--skirt",action="store_true",help="include the PET skirt shell (S4R); default OFF : sealing only, no hoop load on an under-expanded frame, abort cause of early trial runs")
    ap.add_argument("--hold", type=float, default=0.2, help="hold duration (s, before time scaling) so the frame settles before the QoIs are read")
    ap.add_argument("--air",action="store_true", help="device-level crimp + release in air (no heart): radial force + strut-mesh study")
    a=ap.parse_args()
    skirt_on=a.skirt; air=a.air; dev=cfg.DEVICES/a.device; raw=dfull=None
    if air:# device level, heart independent: package frame = world, no V&V part, no anchors, no room skin
        assert not a.tag and a.mu_wall==0, "--air takes no heart options (--tag, --mu_wall)"
        dep=cfg.RUNS/"_device"/a.device/f"air_{a.mesh}"; dep.mkdir(parents=True,exist_ok=True); name=f"{a.device}_{a.mesh}_air"; src = dep / f"{name}.inp"
        T = np.eye(4); s = 1.0; ramp, hold = cfg.T_RAMP, a.hold; anchor_bc, dt_vv, L = [], None, []
        info = dict(id="air", device=a.device, time=dict(ramp_s=ramp, hold_s=hold, time_scale=1.0))
        model = ["*HEADING", f"{name}: AIR crimp + superelastic release of the solid {a.device} frame (device-level radial force, strut-mesh study). mm t s MPa"]
    else:
        assert a.tag, "--tag is required for the in-heart input"
        run=cfg.RUNS/a.id; name=f"{a.id}_{a.level}_{a.tag}"; dep = run / f"deploy_{a.level}_{a.tag}"
        src,raw=dep/f"{name}.inp", dep / f"{name}_03full.inp"
        if "*NODE, NSET=EXP_N" in src.read_text():
            shutil.copyfile(src, raw)
        L=raw.read_text().split("\n"); info=json.loads((dep/f"{name}_info.json").read_text())
        assert info.get("anchors"), "03c needs the FULL-device input (03 --full)"
        dfull=run/(f"device_full_{a.device}" if (run / f"device_full_{a.device}").exists() else "device_full")  # 02b --device folder, else the frozen one
        T=np.array(json.loads((dfull/"device_full.json").read_text())["device_to_world"])
        s = float(info["time"].get("time_scale", 1.0)); ramp, hold = float(info["time"]["ramp_s"]), a.hold*s # 03 ramp (frozen V&V, 0.2 s after 0.1 s crimp procedure); force-BC hold set here
        model,anchor_bc,dt_vv=frozen_vv(L,info)
        model[1]=f"{name}: force controlled deployment (plate crimp + superelastic self-expansion of nitinol like struts of stents, meshed as solid {a.device}, anchors first as in clinical practice). mm t s MPa"
    Rm,tv=T[:3, :3], T[:3, 3]; Wd = lambda P: world(T, P)
    M = np.load(dev / f"{a.mesh}.npz"); SK = np.load(dev / "skirt.npz"); X, H, part = M["X"], M["H"], M["part"]
    PT=np.load(dev/"pattern.npz");ends=[str(e) for e in PT["tie_outer_ends"]] if "tie_outer_ends" in PT.files else ["top","bot"]  # tied outer end circles
    used = np.zeros(len(X), bool); used[H.ravel()] = True; ids = cfg.FORCEBC_IDS; F, S, K = ids["F"], ids["S"], ids["K"]
    span=dict(F=len(X),S=len(SK["Xs"]) if skirt_on else 0,K=len(SK["Xk"]))
    assert F + span["F"] < S and S + span["S"] < K and K + span["K"] < ids["C"] and ids["M"] + 70_000 < ids["RP"], \
        f"device label ranges overlap ({span}): widen cfg.FORCEBC_IDS"
    nid = lambda v: F + np.asarray(v) + 1; eid = np.arange(len(H)) + F + 1; f = lambda v: f"{v:.6f}"
    nset = lambda nm, v: block(f"*NSET, NSET={nm}", [int(F + i + 1) for i in v if used[i]])
    elset = lambda nm, e: block(f"*ELSET, ELSET={nm}", e)
    # frame: nodes are C3D8R superelastic nitinol struts
    m=cfg.NITI_SE; Xw=Wd(X)
    w=["*NODE, NSET=DFRAME_N"]+[f"{F + i + 1}, {f(x)}, {f(y)}, {f(z)}" for i, (x, y, z) in enumerate(Xw) if used[i]]
    w+=["*ELEMENT, TYPE=C3D8R, ELSET=DFRAME"] + [f"{eid[i]}, " + ", ".join(str(F + v + 1) for v in H[i]) for i in range(len(H))]
    w+=elset("DF_OUT", eid[part == 0]) + elset("DF_IN", eid[part == 1]) + elset("DF_TIP", eid[part == 2])
    w += ["*SOLID SECTION, ELSET=DFRAME, MATERIAL=DNITI", ",", "*MATERIAL, NAME=DNITI", "*DENSITY", f"{cfg.NITI_DENSITY:g},", "*ELASTIC", f"{m['E_A']:g}, {m['nu_A']:g}",
          "*SUPERELASTIC", f"{m['E_M']:g}, {m['nu_M']:g}, {m['eps_L']:g}, {m['sL_S']:g}, {m['sL_E']:g}, {m['sU_S']:g}, {m['sU_E']:g}, {m['sCL_S']:g}",
          f"{m['T0']:g}, {m['dsdT_L']:g}, {m['dsdT_U']:g}, {m['epsV_L']:g}", f"*DAMPING, ALPHA={cfg.NITI_ALPHA / s:g}"]
    ties=[]
    for p_,pre in ((0,"o"),(1,"i")):
        el=np.flatnonzero((part==p_) & np.isin(H,M[f"{pre}_seamL"]).any(1))
        w+=elset(f"DSEAML_{pre}", eid[el]) + [f"*SURFACE, TYPE=ELEMENT,NAME=DSEAML_{pre}_S", f"DSEAML_{pre},"]+ nset(f"DSEAM0_{pre}", M[f"{pre}_seam0"])
        w += [f"*SURFACE, TYPE=NODE, NAME=DSEAM0_{pre}_SL", f"DSEAM0_{pre}, 1."];  ties.append((f"DSEAM_{pre}", f"DSEAM0_{pre}_SL", f"DSEAML_{pre}_S", 0.05))
    w+=["*SURFACE,TYPE=ELEMENT, NAME=DIN_ALL","DF_IN,","*SURFACE,TYPE=ELEMENT,NAME=DFR_ALL","DF_OUT,","DF_IN,"]
    for e in ends:
        assert used[M[f"o_{e}"]].any(), f"outer '{e}' end has no nodes: check tie_outer_ends in pattern.npz"
        w+=nset(f"DJ{e.upper()}_O", M[f"o_{e}"]) + [f"*SURFACE,TYPE=NODE,NAME=DJ{e.upper()}_SL",f"DJ{e.upper()}_O, 1."]
    w+= nset("DTIPB", M["t_base"]) + ["*SURFACE, TYPE=NODE, NAME=DTIPB_SL", "DTIPB, 1."]
    ties+= [(f"DJ{e.upper()}", f"DJ{e.upper()}_SL", "DIN_ALL", 0.6) for e in ends] + [("DTIPB", "DTIPB_SL", "DFR_ALL", 0.6)]
    # skirt (S4R PET) tied to the inner faces of the outer struts
    Xk, Qk = SK["Xk"], SK["Qk"]; pet = cfg.PET
    if skirt_on:
        Xs,Qs=SK["Xs"],SK["Qs"]
        w += ["*NODE, NSET=DSKIRT_N"] + [f"{S + i + 1}, {f(x)}, {f(y)}, {f(z)}" for i, (x, y, z) in enumerate(Wd(Xs))]
        w += ["*ELEMENT, TYPE=S4R, ELSET=DSKIRT"] + [f"{S + i + 1}, " + ", ".join(str(S + v + 1) for v in q) for i, q in enumerate(Qs)]
        w+=["*SHELL SECTION,ELSET=DSKIRT,MATERIAL=DPET",f"{pet['t']:g}, 5", "*MATERIAL, NAME=DPET", "*DENSITY", f"{pet['density']:g},", "*ELASTIC", f"{pet['E']:g}, {pet['nu']:g}"]
        sk=[]
        for lab, e in fd.faces_in(H[part==0],eid[part==0],M["o_fin"]).items():
            w+=elset(f"DFIN_{lab}", e); sk.append(f"DFIN_{lab}, {lab}")
        w+=["*SURFACE,TYPE=ELEMENT,NAME=DOUT_INFACE"]+sk+["*SURFACE,TYPE=ELEMENT,NAME=DSKIRT_SPOS","DSKIRT,SPOS"]
        ties.append(("DSKIRT", "DSKIRT_SPOS", "DOUT_INFACE", 0.15))
    
    for tn, sl, ms, tol in ties:
        w += [f"*TIE, NAME={tn}, ADJUST=NO, POSITION TOLERANCE={tol:g}", f"{sl}, {ms}"]
    # ---------------- room skin driven by the untied outer-face strut nodes
    tied=np.zeros(len(X),bool);tied[np.concatenate([M[k] for k in ("o_seam0", "o_seamL", "i_seam0", "i_seamL", "i_top", "i_bot", "t_base")+tuple(f"o_{e}" for e in ends)])]=True
    drv = np.array([v for v in M["o_fout"] if used[v] and not tied[v]])
    if not air:
        dk, jk = cKDTree(X[drv]).query(Xk, k=4); wk = 1.0 / np.maximum(dk, 1e-3); wk /= wk.sum(1, keepdims=True)
        w += ["*NODE, NSET=DSKIN_N"] + [f"{K + i + 1}, {f(x)}, {f(y)}, {f(z)}" for i, (x, y, z) in enumerate(Wd(Xk))]
        w+=["*ELEMENT,TYPE=SFM3D4R,ELSET=DSKIN"] + [f"{K + i + 1}, " + ", ".join(str(K + v + 1) for v in q) for i, q in enumerate(Qk)]
        w+=["*SURFACE SECTION,ELSET=DSKIN","*EQUATION"]
        for i in range(len(Xk)):
            for dof in (1, 2, 3):
                t_ = [f"{F + drv[jk[i, k]] + 1}, {dof}, {-wk[i, k]:.6f}" for k in range(4)]
                w += ["5", f"{K + i + 1}, {dof}, 1.0, " + ", ".join(t_[:2]), ", ".join(t_[2:])]
        w += ["*ELEMENT, TYPE=MASS, ELSET=DSK_MASS"] + [f"{ids['M'] + i + 1}, {K + i + 1}" for i in range(len(Xk))] + ["*MASS, ELSET=DSK_MASS", f"{cfg.SKIN_NODE_MASS:g},"]
    # ---------------- device self-contact surfaces (zones overlapping by construction at ties excluded)
    near=np.zeros(len(X),bool); kd=cKDTree(X)
    near[np.unique(np.concatenate([np.array(g_, int) for g_ in kd.query_ball_point(X[np.flatnonzero(tied)], cfg.SELF_CONTACT_EXCL)]))] = True; excl = near[H].any(1)
    w += elset("DC_OUT", eid[(part == 0) & ~excl]) + elset("DC_IN", eid[(part == 1) & ~excl])
    w+=["*SURFACE,TYPE=ELEMENT,NAME=DCOUT_S","DC_OUT,","*SURFACE,TYPE=ELEMENT,NAME=DCIN_S","DC_IN,","*SURFACE,TYPE=ELEMENT,NAME=DTIP_S","DF_TIP,","*SURFACE,TYPE=ELEMENT,NAME=DOUTALL_S","DF_OUT,"] + ([] if air else ["*SURFACE,TYPE=ELEMENT,NAME=DSKIN_S","DSKIN,"])
    w+=["*SURFACE,TYPE=ELEMENT,NAME=DSK_S","DSKIRT,"] if skirt_on else []
    # ---------------- crimp ratio: device-calibrated; start clearance checked if the device's crimped skin is known
    r0 = float(np.hypot(X[used, 0], X[used, 1]).max()) + cfg.PLATE_GAP; lam = a.lam; clear_min = None
    ck = dev / f"crimped_skin_lam{lam:.2f}.npz"
    if ck.exists() and not air:
        mp = np.load(run / "mesh" / f"{a.id}_wall_{a.level}_map.npz"); r_ = vtk.vtkXMLUnstructuredGridReader()
        r_.SetFileName(str(run / "mesh" / f"{a.id}_wall_{a.level}.vtu")); r_.Update()
        Wall = vtk_to_numpy(r_.GetOutput().GetPoints().GetData()).astype(float)[mp["coarse_nodes"]]
        AB = np.load(info["anchors"]); nA = int(AB["n"])
        pts = np.vstack([np.vstack([0.5 * (AB[f"C{k}"][:-1] + AB[f"C{k}"][1:])[AB["cuff_mask"][k]], AB[f"C{k}"][-1:]]) for k in range(nA)])
        clear_min = float(np.min(start_clearance(np.load(ck)["Xk"], T, Wall, dict(pts=pts, r=float(AB["ball_r"])))))
        if clear_min < cfg.CRIMP_CLEAR:
            raise SystemExit(f"{name}: crimped skin only {clear_min:.2f} mm inside wall/anchors (< {cfg.CRIMP_CLEAR}) -> this heart needs lam < {lam}: FLAG, not written")
    # ---------------- plates (package frame -> world)
    zl, zh = X[used, 2].min() - 3.0, X[used, 2].max() + 5.0; n, hp = cfg.PLATES_N, cfg.PLATE_FACET
    half = r0 * np.tan(np.pi / n) * 1.05; ny = int(np.ceil(2 * half / hp)); nz = int(np.ceil((zh - zl) / hp)); pn, pe, plates = ids["C"], ids["C"], []
    for k in range(n):
        th = 2 * np.pi * k / n; er = np.array([np.cos(th), np.sin(th), 0.0]); et = np.array([-np.sin(th), np.cos(th), 0.0]); idx = {}; pts_ = []
        for j, z in enumerate(np.linspace(zl, zh, nz + 1)):
            for i, y in enumerate(np.linspace(-half, half, ny + 1)):
                pn += 1; idx[i, j] = pn; pts_.append((pn, r0 * er + y * et + np.array([0, 0, z])))
        Pw = Wd(np.array([q for _, q in pts_]))
        w += [f"*NODE, NSET=DPL{k}_N"] + [f"{q[0]}, {f(x)}, {f(y)}, {f(z)}" for q, (x, y, z) in zip(pts_, Pw)]
        w += [f"*ELEMENT, TYPE=R3D4, ELSET=DPL{k}"] + [f"{pe + 1 + j * ny + i}, {idx[i, j]}, {idx[i, j + 1]}, {idx[i + 1, j + 1]}, {idx[i + 1, j]}" for j in range(nz) for i in range(ny)]
        pe += ny * nz; pn += 1; c = Wd((r0 * er)[None])[0]
        w += ["*NODE, NSET=DPLRP", f"{pn}, {f(c[0])}, {f(c[1])}, {f(c[2])}", f"*RIGID BODY, REF NODE={pn}, ELSET=DPL{k}"]; plates.append((pn, er))
    w += ["*ELSET, ELSET=DPLATES"] + [", ".join(f"DPL{k}" for k in range(n))] + ["*NSET, NSET=DPLRP"] + [", ".join(str(p) for p, _ in plates)]
    w += ["*ELEMENT, TYPE=MASS, ELSET=DPLM"] + [f"{ids['M'] + 60_000 + k + 1}, {p}" for k, (p, _) in enumerate(plates)] + ["*MASS, ELSET=DPLM", f"{cfg.PLATE_NODE_MASS:g},"]
    w += ["*ELEMENT, TYPE=ROTARYI, ELSET=DPLI"] + [f"{ids['M'] + 61_000 + k + 1}, {p}" for k, (p, _) in enumerate(plates)]
    w += ["*ROTARY INERTIA, ELSET=DPLI", f"{cfg.PLATE_NODE_MASS:g}, {cfg.PLATE_NODE_MASS:g}, {cfg.PLATE_NODE_MASS:g}", "*SURFACE, TYPE=ELEMENT, NAME=DPL_S", "DPLATES,"]
    # ---------------- delivery surrogate on the paddle ends, V&V part set, temperature
    rp = ids["RP"]; pc = tv + Rm @ np.array([0.0, 0.0, float(np.mean(X[M["t_end"], 2]))])
    w += nset("DPADDLES", M["t_end"]) + ["*NODE, NSET=DRP", f"{rp}, {pc[0]:.6f}, {pc[1]:.6f}, {pc[2]:.6f}", "*TRANSFORM, NSET=DRP, TYPE=R",
          ", ".join(f"{v:.6f}" for v in Rm[:, 0]) + ", " + ", ".join(f"{v:.6f}" for v in Rm[:, 1]),
          "*SURFACE, TYPE=NODE, NAME=DPAD_S", "DPADDLES, 1.", f"*COUPLING, CONSTRAINT NAME=DELIVERY, REF NODE={rp}, SURFACE=DPAD_S",
          "*DISTRIBUTING, WEIGHTING METHOD=UNIFORM"] + ([] if air else ["*ELSET, ELSET=VV_PART","WALL, ANC_B, "+", ".join(f"SUP{k}" for k in range(8))]) + ["*INITIAL CONDITIONS, TYPE=TEMPERATURE", f"DFRAME_N, {m['T0']:g}"]
    
    # ---------------- amplitudes, steps
    t_cr=a.t_crimp*s;t1=t_cr if air else max(t_cr,ramp);t2=t1+ramp; t3=t2+hold; back=(cfg.OPEN_LAMBDA-1.0)/(lam-1.0)
    pts_ = [(0.0, 0.0), (t_cr, 1.0)] + ([(t1, 1.0)] if t1 > t_cr + 1e-9 else []) + [(t2, back), (t3, back)]; flat = [f"{x:g}, {y:.6f}" for x, y in pts_]
    w+=["*AMPLITUDE,NAME=CRIMPER,DEFINITION=SMOOTH STEP,TIME=TOTAL TIME"]+ [", ".join(flat[i:i + 4]) for i in range(0, len(flat), 4)]
    Up = [(p, ((lam - 1.0) * r0 * er) @ Rm.T) for p, er in plates]
    dev_pairs=["DPL_S, DOUTALL_S","DPL_S, DTIP_S", "DCOUT_S, DCOUT_S", "DCIN_S, DCIN_S", "DCOUT_S, DCIN_S"] + (["DSK_S, DCIN_S", "DSK_S, DSK_S"] if skirt_on else [])
    pairs1=dev_pairs+([] if air else ["SKIN_SURF,WALL_INNER","BALL_SURF,WALL_INNER"])
    pairs2=pairs1 + ([] if air else ["DSKIN_S,WALL_INNER"]+(["SKINARM_SURF,DSKIN_S"] if any("NAME=SKINARM_SURF" in l for l in L) else []) + ["BALL_SURF,DSKIN_S"]) # arm skin only if 03 wrote one

    if air:
        dt_ball=None; dtf=a.dt_frame*s
    else:
        ABk = np.load(info["anchors"]); rb, ra, Le = float(ABk["ball_r"]), float(ABk["arm_r"]), float(ABk["elem"])     # rigid ball on the beam tip: its rotary inertia is NOT mass-scaled
        Ib = 0.4 * cfg.NITI_DENSITY * 4.0 / 3.0 * np.pi * rb ** 5; EI = float(info["anchor_model"]["E_eff_MPa"]) * np.pi * ra ** 4 / 4
        dt_ball = 2.0 * np.sqrt(Ib / (4.0 * EI / Le))                                    # rotational stability limit of the ball-on-beam tip mode
        dtf = min(a.dt_frame * s, cfg.DT_BALL_SAFETY * dt_ball)                           # frame target (sets the increment) capped below that limit
    

    def outs(Ts,k):
        o=[f"*OUTPUT,FIELD,NUMBER INTERVAL={20 if k==2 else 10}","*NODE OUTPUT","U,UR,RF","*CONTACT OUTPUT,GENERAL CONTACT","CSTRESS,CDISP,CFORCE",
                f"*OUTPUT,FIELD,NUMBER INTERVAL={cfg.ELEM_OUT_INTERVAL}","*ELEMENT OUTPUT,ELSET=WALL","ESEDEN,EVOL,S,LE,ELASE,EMSF",
                "*ELEMENT OUTPUT,ELSET=DFRAME","S,LE,ELASE,EMSF","*ELEMENT OUTPUT,ELSET=DSKIRT","S,LE,EMSF","*ELEMENT OUTPUT,ELSET=ANC_B","S,LE,SF",f"*OUTPUT,HISTORY,TIME INTERVAL={Ts/100:g}",
                "*ENERGY OUTPUT", "ALLKE, ALLIE, ALLAE, ALLVD, ALLWK, ETOTAL","*ENERGY OUTPUT, ELSET=WALL","ALLKE,ALLIE,ALLAE,ALLVD","*ENERGY OUTPUT,ELSET=ANC_B","ALLKE,ALLIE,ALLVD","*ENERGY OUTPUT,ELSET=DFRAME","ALLKE,ALLIE,ALLSE,ALLAE,ALLVD,ALLPD",
                "*ENERGY OUTPUT,ELSET=DSKIRT","ALLKE,ALLIE,ALLSE,ALLAE","*NODE OUTPUT,NSET=DRP","U1,U2,U3","*NODE OUTPUT, NSET=DPLRP", "U1, U2, U3, RF1, RF2, RF3",
                "*CONTACT OUTPUT, SURFACE=WALL_INNER","CFN,CAREA"]+(["*CONTACT OUTPUT, SURFACE=DSKIN_S","CFN,CAREA"] if k else []) 
        drop=(["*ELEMENT OUTPUT,ELSET=DSKIRT","*ENERGY OUTPUT,ELSET=DSKIRT"] if not skirt_on else [])
        drop+=(["*ELEMENT OUTPUT,ELSET=WALL","*ELEMENT OUTPUT,ELSET=ANC_B","*ENERGY OUTPUT, ELSET=WALL","*ENERGY OUTPUT,ELSET=ANC_B","*CONTACT OUTPUT, SURFACE=WALL_INNER","*CONTACT OUTPUT, SURFACE=DSKIN_S"] if air else [])
        for key in drop:
            if key in o:
                i=o.index(key); o=o[:i]+o[i+2:]
        return o

    st=[]
    for k, (nm,Ts,pairs) in enumerate([("CRIMP" if air else "CRIMP_ANCHORS",t1,pairs1),("RELEASE",ramp,pairs2),("HOLD",hold,None)]):
        st += [f"*STEP, NAME={nm}, NLGEOM=YES", "*DYNAMIC, EXPLICIT", f", {Ts:g}"]
        if k == 0 and not air:
            st += [f"*FIXED MASS SCALING, ELSET=VV_PART, DT={dt_vv:g}, TYPE=BELOW MIN"]       # the V&V part exactly as 03 (wall, supports, anchors)
        st += [f"*VARIABLE MASS SCALING, ELSET=DFRAME, DT={dtf:g}, TYPE=BELOW MIN, FREQUENCY={cfg.MS_FREQUENCY}"]   # every step
        if skirt_on:
            st += [f"*VARIABLE MASS SCALING, ELSET=DSKIRT, DT={dtf:g}, TYPE=BELOW MIN, FREQUENCY={cfg.MS_FREQUENCY}"]
        if k == 0:
            st += (["*BOUNDARY, AMPLITUDE=RAMP"] + anchor_bc if anchor_bc else []) + ["*BOUNDARY", "DRP, 3, 6", "DPLRP, 4, 6", "*BOUNDARY, AMPLITUDE=CRIMPER"]
            st += [f"{p}, {d_ + 1}, {d_ + 1}, {u[d_]:.6f}" for p, u in Up for d_ in range(3)]
        if pairs:
            st+=["*CONTACT","*CONTACT INCLUSIONS"]+pairs+["*CONTACT PROPERTY ASSIGNMENT",", , CPROP"]
            if a.mu_wall>0 and "DSKIN_S,WALL_INNER" in pairs: #friction sentitivity for full device BC run, frame wall pair only
                st+=["DSKIN_S,WALL_INNER,CPROP_MU"]
        st+=outs(Ts,k)+["*END STEP"]
    if air:
        w+=["*SURFACE INTERACTION, NAME=CPROP","*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD"]
    if a.mu_wall >0: #same law as CPROP+Coulomb Friction
        w+=["*SURFACE INTERACTION, NAME=CPROP_MU","*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD","*FRICTION",f"{a.mu_wall:g}"]
    src.write_text("\n".join(model + w + st) + "\n")
    n_nodes=count_nodes(model+w)
    info.update(bc="force", time=dict(info["time"], phases=dict(crimp=[0.0, t_cr], anchors=[0.0,0.0 if air else  ramp], release=[t1, t2], hold=[t2, t3]), total_s=t3),
                forcebc=dict(device=a.device, mesh=a.mesh, mesh_qc=json.loads((dev / f"{a.mesh}_qc.json").read_text()), lam=lam, start_clearance_min_mm=clear_min, clear_mm=cfg.CRIMP_CLEAR, r0_plates=r0, open_lambda=cfg.OPEN_LAMBDA, plates=n,
                             t_crimp=t_cr, dt_frame=dtf, dt_vv=dt_vv, alpha_frame=cfg.NITI_ALPHA / s, time_scale=s, ids=ids, niti=cfg.NITI_SE, pet=cfg.PET,
                             room_mm=cfg.NATIVE_LEAFLET_THICKNESS, device_full=dfull.name if dfull else None,air=air,outer_tied_ends=ends,mu_wall=a.mu_wall,skirt=skirt_on, n_hex=int(len(H)), n_frame_nodes=int(used.sum()), n_skin_drivers=int(len(drv)),
                             excluded_from_self_contact=int(excl.sum()), model_nodes_approx=n_nodes, pairs_step1=pairs1, pairs_step2=pairs2,
                             delivery="DRP: U3, UR1-3 held, U1-U2 free (distributing coupling to the paddle ends)", source_inp=raw.name if raw else None), dt_ball=dt_ball)
    (dep / f"{name}_info.json").write_text(json.dumps(info, indent=1))
    assert n_nodes < cfg.MAX_NODES, f"model has ~{n_nodes} nodes > licence cap {cfg.MAX_NODES}"
    print(f"{name}: force BC written ({a.device}/{a.mesh}: {len(H)} hex; lam {lam:.2f}, start clearance {'%.2f mm' % clear_min if clear_min is not None else 'not yet known (07f checks)'}; "
          f"s {s:.2f}: crimp {t_cr:g} s, anchors {0 if air else ramp:g} s, release {t1:g}-{t2:g} s, hold to {t3:g} s; dt_frame {dtf:g} s, alpha {cfg.NITI_ALPHA / s:g}/s; "
          f"V&V DT {dt_vv if dt_vv else '-'} s; ~{n_nodes} nodes)")

if __name__=="__main__":
    main()
    
            
    


