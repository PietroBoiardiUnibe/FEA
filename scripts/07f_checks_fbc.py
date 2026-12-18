"""
Credibility checks and QoIs of ONE run, stage-0 prescribed displacement or force controlled BC (crimping and release as self expansion),from <name>_results.npz (05f).
Same function for every run, so the two boundary conditions are judged by IDENTICAL definitions (fair comparison).

Usage: python 07f_checks_fbc.py --id SYN_0001 --level L3 --tag cen_hard_ramp0.2_fbc_ct [--npz path]
Reads : runs/<id>/deploy_<level>_<tag>/<name>_results.npz, <name>_info.json, <name>.dat/.sta (Abaqus problem size, solver),
        runs/<id>/<device_full folder>/device_full.json + anchors_beam.npz, runs/<id>/mesh/<id>_wall_<level>.vtu (TV annulus), cfg.PLANS/<id>_plan.json
Writes: runs/<id>/deploy_<level>_<tag>/post/<name>_checks.json  (rows = the tables of the run summary; geometry = per-angle / per-anchor arrays) and prints them.

Rows: dict(group, check, value, unit, gate, verdict, note); verdict PASS | FLAG | INFO (reported only, no gate)
QUASI-STATIC EXPLICIT GATES per parts and per phase: KE/IE < 5 % (release, hold), artificial (hourglass) energy ALLAE/IE < 5 % wall, < 10 % frame
(frame: against its PEAK internal energy, the frame unloads after the release), no ALLAE growth after the crimp, total-energy drift < 1 %,
settling (last 0.025 s: change < 1 %), penetration < 0.3 mm.
RADIAL FORCE is measured on the WALL side as sum of radial component of the contact forces (CNORMF) on the wall nodes due to skin contacting upon stent frame expansion, 
identical for both BCs; hoop force = F_r / (2 pi) (Mummert 2013).
GEOMETRY (end of hold, plan frame on the cuff axis, + n = toward the ventricle): TV annulus sizing (perimeter, area, Dp, Da, eccentricity;
planned vs post oversizing), seal line (closest device-tissue gap per 3 deg), contact band, landing (every anchor ventricular of the DEFORMED
annulus), crimp start clearance (crimped room skin vs wall at the end of the crimp), anchor bending strain / stress (measured arm section).
"""
import argparse
import importlib.util
import json
import re
from pathlib import Path
import numpy as np
import pyvista as pv
import vtk
import fea_config as cfg
import fea_common as fc
import native_post as nat

GATE=dict(ke_ie=0.05, ke_end=0.01,ae_wall=0.05,ae_frame=0.1,ae_growth=0.01,etotal=0.01,settle=0.01,settle_mm=0.05,penetration=0.3,seal=0.3)
WINDOW_SETTLE=0.025 # s settling window at the end of hold phase
LE_START=350.0/54440.0  # transformation start strain (sL_S / E_A)
NBIN=120
rows=[]
geo={}

class NPZ(dict):
    """results npz read ONCE into memory (np.load re-reads + copies a member on EVERY access: Z["U"][k] in a loop = the whole U each time)"""
    def __init__(self, path):
        with np.load(path) as f:
            super().__init__({k: f[k] for k in f.files})
        self.files = list(self)

def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(cfg.__file__).with_name(f"{name}.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def add(group,check,value,unit="",gate="",verdict="INFO",note=""):
    rows.append(dict(group=group, check=check, value=value if (value is None or isinstance(value, str)) else float(value), unit=unit, gate=gate, verdict=verdict, note=note))

def ok(cond):
    return "PASS" if cond else "FLAG"

def hist(Z,name):
    return Z[name] if name in Z.files else None

def at(h,t):
    return float(np.interp(t, h[:, 0], h[:, 1]))

def windows(info):
    """phase windows on the total time axis: stage 0 = ramp, hold; force BC = crimp (+ anchors), release, hold """
    tm=info["time"]; ph=tm.get("phases")
    if ph:
        t1=ph["release"][0]
        return dict(crimp=(0.0,t1),release=tuple(ph["release"]),hold=tuple(ph["hold"]))
    return  dict(ramp=(0.0,tm["ramp_s"]), hold=(tm["ramp_s"],tm["ramp_s"]+tm["hold_s"]))


def portable(run,p):
    """a path recorded in the info (built elsewhere) -> the same file inside THIS run tree if present (archived trees stay self-contained)"""
    q = run / Path(p).parent.name / Path(p).name
    return q if q.exists() else Path(p)

def energy_checks(Z,W):
    """KE/IE and ALLAE/IE per part and per phase: ALLAE growth; total-energy drift"""
    for part,gae in (("WALL",GATE["ae_wall"]),("DFRAME",GATE["ae_frame"]),("DSKIRT", GATE["ae_frame"]),("ANC_B",None),("ASM", None)):
        ke,ie,ae=hist(Z,f"hist_{part}_ALLKE"),hist(Z,f"hist_{part}_ALLIE"),hist(Z,f"hist_{part}_ALLAE")
        if ke is None or ie is None:
            continue
        t = ie[:, 0]; keI = np.interp(t, ke[:, 0], ke[:, 1]); meaningful = ie[:, 1] > 0.05 * ie[:, 1].max()      # ratios are meaningless while IE ~ 0
        for ph, (a,b) in W.items():
            m = (t >= a - 1e-12) & (t <= b + 1e-12) & meaningful
            if not m.any():
                continue
            r=keI[m]/ie[m,1]
            gate=(part=="WALL" and ph in ("ramp","release")) or ph=="hold" # the device is gated only where QoIs are read: the end of the hold
            why="" if gate else ("crimp: nothing is reported from the crimped state" if ph=="crimp" else "transient by design (crimp 0.1 s + release 0.2 s, mass-scaled frame): device QoIs are read only at the end of the hold, after settling" if part in ("DFRAME","DSKIRT") else
                                 "prescribed-motion parts (anchors, driven envelope) carry kinetic energy by construction: reported, gated at hold")
            add("quasi-static",f"KE/IE {part} {ph} (max)",100*r.max(),"%","<5%" if gate else "reported", ok(r.max()<GATE["ke_ie"]) if gate else "INFO", why)
            if ph=="hold" and part in ("WALL","DFRAME"):
                add("quasi-static", f"KE/IE {part} at the end of the hold", 100 * r[-1], "%", f"< {100 * GATE['ke_end']:g} %", ok(r[-1] < GATE["ke_end"]), "the state the QoIs are read from is at rest")
        if ae is not None:
            peak=part in ("DFRAME","DSKIRT") # the frame UNLOADS after the release: its IE falls while the AE made in the crimp stays -> judge AE against the PEAK IE
            for ph, (a,b) in W.items():
                iE=at(ie,b); aE=at(ae,b); den=ie[:,1].max() if peak else iE
                if iE>0 and ph in("crimp","ramp","hold"):
                    add("quasi-static",f"ALLAE/{'IE_peak' if peak else 'IE'} {part} end of {ph}", 100 * aE / den, "%", f"< {100 * gae:g} %" if gae else "reported", ok(aE / den < gae) if gae else "INFO",
                        "hourglass energy / PEAK internal energy of the part (it unloads after the release)" if peak else "hourglass + distortion control energy / internal energy")
                    if peak and ph == "hold":
                        add("quasi-static", f"ALLAE/IE {part} end of hold (current IE)", 100 * aE / iE, "%", "reported", "INFO", "inflated by the falling IE of the unloaded frame: not a gate")
            if gae is not None and "crimp" in W:
                g = (at(ae, W["hold"][1]) - at(ae, W["crimp"][1])) / ie[:, 1].max()
                add("quasi-static", f"ALLAE growth after the crimp {part}", 100 * g, "% of max IE", f"< {100 * GATE['ae_growth']:g} %", ok(g < GATE["ae_growth"]), "no artificial energy added in release + hold")
    et,ie=hist(Z,"hist_ASM_ETOTAL"), hist(Z,"hist_ASM_ALLIE")
    if et is not None and ie is not None:
        d = np.abs(et[:, 1]).max() / ie[:, 1].max()
        add("quasi-static", "total energy balance |ETOTAL| max / IE max", 100 * d, "%", "< 1 %", ok(d < GATE["etotal"]), "energy conservation of the explicit solution")

def wall_force(Z,o,ez):
    """per frame radial/axial/lateral components of the contact force on tje wall nodes contact points about the valve axis"""
    lab = Z["labels"]; row = {int(l): i for i, l in enumerate(lab)}; L = Z["cnormf_labels"]; C = Z["cnormf"]
    w = set(Z["wall_nodes"].tolist()); sel = np.array([int(l) in w for l in L]); idx = np.array([row[int(l)] for l in L[sel]])
    Fr,Fz,Fl,Fa=[],[],[],[]
    for k in range(len(Z["times"])):
        x = Z["X0"][idx] + Z["U"][k][idx]; v = x - o; v = v - np.outer(v @ ez, ez); er = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        F = C[k][sel]; Fr.append(float(np.einsum("ij,ij->", F, er)))
        Fz.append(float(F.sum(0)@ez)); Fl.append(float(np.linalg.norm(F.sum(0)-(F.sum(0)@ez)*ez))); Fa.append(float(np.linalg.norm(F,axis=1).sum()))
    return np.array(Fr),np.array(Fz), np.array(Fl), np.array(Fa)

def force_checks(Z,info,o,ez):
    t=Z["times"]
    if "cnormf" not in Z.files:
        add("QoI","radial force on the wall",None,"N","","INFO","not available: no CFORCE contact output in this run")
        return None

    Fr,Fz,Fl,Fa=wall_force(Z,o,ez)

    add("QoI","radial force on the wall, end of hold", Fr[-1],"N","","INFO","sum of F.e_r over wall contact nodes about the valve axis (same for every BC)")
    add("QoI","hoop force, end of hold (F_r / 2 pi)",Fr[-1]/(np.pi*2),"N","","INFO", "Mummert et al. 2013 definition; aortic in-tissue range 6-20 N (plausibility only)")
    add("QoI", "sum of |contact forces| on the wall, end of hold", Fa[-1], "N", "", "INFO", "")
    add("QoI", "net lateral force (asymmetry), end of hold", Fl[-1], "N", "", "INFO", "vector sum in the annular plane = off-centre loading")
    add("QoI", "net axial force on the wall, end of hold", Fz[-1], "N", "", "INFO", "+ = toward the ventricle (pushes the device atrially = anchors must hold it)")
    add("QoI", "peak radial force during the run", Fr.max(), "N", "", "INFO", "")
    hold0=t[-1] - WINDOW_SETTLE; m=t>=hold0-1e-12
    if m.sum()>=2:
        s=abs(Fr[-1] - Fr[m][0])/max(abs(Fr[-1]),1e-6)
        add("quasi-static", "settling: radial force change over the last 0.025 s", 100 * s, "%", "< 1 %", ok(s < GATE["settle"]), "a number read at the end of the hold must not still be moving")

    return Fr

def mises(S):
    return np.sqrt(0.5 * ((S[:, 0] - S[:, 1]) ** 2 + (S[:, 1] - S[:, 2]) ** 2 + (S[:, 2] - S[:, 0]) ** 2) + 3 * (S[:, 3] ** 2 + S[:, 4] ** 2 + S[:, 5] ** 2))

def le_max(e):
    T = np.zeros((len(e), 3, 3)); T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = e[:, 0], e[:, 1], e[:, 2]
    T[:, 0, 1] = T[:, 1, 0] = e[:, 3]; T[:, 0, 2] = T[:, 2, 0] = e[:, 4]; T[:, 1, 2] = T[:, 2, 1] = e[:, 5]
    return np.linalg.eigvalsh(T)[:, -1]


def wall_checks(Z,info):
    U=Z["U"][-1][np.searchsorted(Z["labels"],Z["wall_nodes"])];um=np.linalg.norm(U,axis=1)
    add("QoI", "wall displacement |U| median / p99 / max", f"{np.median(um):.2f} / {np.percentile(um, 99):.2f} / {um.max():.2f}", "mm", "", "INFO", "end of hold, all wall nodes")
    if "elem_LE" in Z.files:
        le=le_max(Z["elem_LE"][-1])
        add("QoI","wall max principal log strain median/ p95 / p99", f"{100*np.median(le):.1f}/{100 * np.percentile(le, 95):.1f} / {100 * np.percentile(le, 99):.1f}", "%", "", "INFO", "element averages, end of hold")
    if "elem_S" in Z.files:
        vm=mises(Z["elem_S"][-1].astype(float))
        add("QoI","wall von Mises stress median / p99", f"{1000 * np.median(vm):.1f} / {1000 * np.percentile(vm, 99):.1f}", "kPa", "", "INFO", "placeholder wall law: relative use only (UQ on the law)")
        if "cpress" in Z.files:
            p = Z["cpress"][-1][np.isin(Z["cpress_labels"], Z["wall_nodes"])]; add("QoI","wall contact pressure p99 / max (nodal)", f"{1000 * np.percentile(p[p > 0], 99) if (p > 0).any() else 0:.1f} / {1000 * p.max():.1f}", "kPa", "", "INFO", "")
            ca=hist(Z,"hist_CAREA_WALL_INNER")
            if ca is not None:
                add("QoI","wall contact area, end of hold",ca[-1,1],"mm2","","INFO","")
            if "copen_labels" in Z.files:
                pen=max(0.0,-float(Z["copen"][-1].min())); pen_all=max(0.0,-float(Z["copen"].min()))
                add("quasi-static","max penetration, end of hold",pen,"mm",f"< {GATE['penetration']:g} mm", ok(pen < GATE["penetration"]), "COPEN < 0 of the tracked nodes (stage-0 definition: L3 0.141 mm + U_num 0.093)")
                add("quasi-static","max penetration, any frame",pen_all,"mm","reported","INFO","transient maxima (e.g. anchor balls pressing on the wall during the ramp)")

def device_checks(Z,info,o,ez):
    if "frame_nodes" not in Z.files:
        return 
    ph=info["time"]["phases"]; t1,t3=ph["release"][0], ph["hold"][1]
    # frame ring (widest axial band): nominal vs end of hold
    lab = Z["labels"]; row = np.searchsorted(lab, Z["frame_nodes"]); x0 = Z["X0"][row]; x1 = x0 + Z["U"][-1][row]
    def rad(x):
        v = x - o; z = v @ ez; v = v - np.outer(z, ez); return np.linalg.norm(v, axis=1), z
    r0, z0 = rad(x0); r1, _ = rad(x1); bins = np.floor(z0).astype(int); best = max(set(bins), key=lambda b: r0[bins == b].mean() if (bins == b).sum() > 50 else 0)
    rn, re_ = r0[bins == best].mean(), r1[bins == best].mean()
    add("QoI","frame equatorial radius, nominal -> end of hold",f"{rn:.2f} -> {re_:.2f}", "mm", "", "INFO", "mean radius of the widest 1-mm band")
    add("QoI","under-expansion of the frame (1 - r_end / r_nominal)", 100 * (1 - re_ / rn), "%", "", "INFO", "0 = full self-expansion; > 0 = the wall holds the frame back")
    t=Z["times"];ks=np.flatnonzero(t>=t[-1] - WINDOW_SETTLE - 1e-12);band = bins == best
    if len(ks) >= 2:                                                                                       # geometric settling of the frame
        rk=[rad(x0+Z["U"][k][row])[0][band].mean() for k in ks]
        add("quasi-static", "settling: frame radius change over the last 0.025 s", max(rk) - min(rk), "mm", f"< {GATE['settle_mm']:g} mm",ok(max(rk) - min(rk) < GATE["settle_mm"]), "the frame must be at rest where the QoIs are read (damping + inertia forces vanish only at rest)")
    v=x1-o; v=v-np.outer(v@ez,ez); xy=v[band]; ev=np.linalg.eigvalsh(np.cov((xy - xy.mean(0)).T))[1:]      # in-plane vectors (3D): drop the zero eigenvalue along ez
    add("QoI", "frame eccentricity, end of hold (1 - b/a, widest band)", 100 * (1 - np.sqrt(ev[0] / ev[1])), "%", "", "INFO", "Penta 2025 CT (EVOQUE, end-systole): overall frame eccentricity 33.2 % (25-45 %), definition not stated: plausibility only")
    if "drp" in Z.files and len(Z["drp"]):
        n = int(Z["drp"][0]); u = [hist(Z, f"hist_n{n}_U{i}") for i in (1, 2, 3)]
        if u[0] is not None and u[1] is not None:
            U = np.array([x[-1, 1] if x is not None else 0.0 for x in u])
            if "pullback" in info:                                    # capture decks: the DRP also carries the prescribed pull-back d_stop
                e = np.array(info["pullback"]["d_stop_mm"]); s = float(np.linalg.norm(U - (U @ e) / (e @ e) * e)); note = "free DRP motion, prescribed pull-back removed"
            else:
                s = float(np.hypot(U[0], U[1])); note = "U1-U2 of DRP are free"
            add("QoI", "self-centring: in-plane shift of the delivery node, end", s, "mm", "", "INFO", note)
    if "RF_rp" in Z.files and Z["RF_rp"].shape[1]:
        rf=np.linalg.norm(Z["RF_rp"],axis=2).sum(1); add("QoI","crimp force (sum |RF| plates), peak", rf.max(), "N", "", "INFO", "radial reaction on the 12 plates (RRF branch)")

    #sanity checks for superelastic behavior
    if "dev_times" in Z.files and "frame_LEmax" in Z.files:
        dt_=Z["dev_times"]; LE=Z["frame_LEmax"]; Sm=Z["frame_Smises"]
        kc,kh=int(np.argmin(np.abs(dt_-t1))),int(np.argmin(np.abs(dt_-t3)))
        a=LE[kc]; add("superelastic","frame LE max principal at crimp end p50/p99/max",f"{100 * np.median(a):.2f} / {100 * np.percentile(a, 99):.2f} / {100 * a.max():.2f}", "%", "p99 < 8 %", ok(np.percentile(a, 99) < 0.08), "recoverable nitinol range ~6-8 % (no plasticity in the model)")
        add("superelastic","frame share transformed / >6% / >8% at crimp end",f"{100 * (a > LE_START).mean():.1f} / {100 * (a > 0.06).mean():.1f} / {100 * (a > 0.08).mean():.1f}", "% of elements", "", "INFO", "transformed = LE > sL_S / E_A (0.64 %)")
        add("superelastic","frame Mises stress at crimp end p99 / max",f"{np.percentile(Sm[kc], 99):.0f} / {Sm[kc].max():.0f}", "MPa", "", "INFO", "loading plateau sL 350-375 MPa; above sL_E = fully transformed (martensite elastic)")
        b=LE[kh]; air=len(Z["wall_nodes"])==0 # recovery is a gate only for a FREE frame (air); in the heart the wall holds it
        add("superelastic","frame LE after release + hold p99 / max / elements > 1 %", f"{100 * np.percentile(b, 99):.2f} / {100 * b.max():.2f} / {int((b > 0.01).sum())}", "% | % | n",
            "p99 < 1 %" if air else "reported", ok(np.percentile(b, 99) < 0.01) if air else "INFO",
            "recovery: a free frame returns to ~0; residual = locked contact or constraint" if air else "in the heart the frame stays loaded by the wall: strain of the deployed (under-expanded) state")
        tr=b>LE_START
        if tr.any():
            add("superelastic","frame Mises at end of hold, transformed elements p50 / p99", f"{np.median(Sm[kh][tr]):.0f} / {np.percentile(Sm[kh][tr], 99):.0f}", "MPa", "", "INFO", "compare with the unloading plateau sU 120-152 MPa")

    #geometry : annular sizing, seal line, landing, crimp clearance, anchors
def anchors(Z, info, run):
    """[(stress-free deployed centre line Cs (world), result rows of its beam nodes)] per anchor + (arm_r, ball_r, t_arm, E_arm); None if no anchors"""
    if not info.get("anchors") or not len(Z["anc_nodes"]):
        return None
    m15 = load("15_anchor_series"); AB = np.load(portable(run, info["anchors"])); nid, out = m15.ANC_N0, []
    for k in range(int(AB["n"])):
        n_ = len(AB[f"C{k}"]); out.append((AB[f"C{k}"], np.searchsorted(Z["labels"], np.arange(nid + 1, nid + 1 + n_)))); nid += n_
    sec = (float(AB["arm_t"]), cfg.NITI_SE["E_A"], "measured (02e 9b)") if "arm_t" in AB.files else (0.5, 50_000.0, "assumed 0.5 x 1.0 mm")
    return out, float(AB["arm_r"]), float(AB["ball_r"]), sec

def curvature(C):
    """discrete curvature (1/mm) at every centre-line node: turning of the unit tangent per mean segment length (ends copy their neighbour)"""
    d=np.diff(C,axis=0); l=np.linalg.norm(d,axis=1); t=d/l[:,None]; k=np.zeros(len(C))
    k[1:-1] = np.linalg.norm(t[1:] - t[:-1], axis=1) / (0.5 * (l[:-1] + l[1:])); k[0], k[-1] = k[1], k[-2]; return k

def anchor_bending(Z,A):
    """bending strain (%) per output frame and anchor=max over the flexible arm of kappa - kappa0| t / 2 (rigid tip inside the ball excluded) """
    an,arm_r,ball_r,(t_arm,E_arm,_)=A; out=np.zeros((len(Z["times"]),len(an)))
    for j , (Cs,r_) in enumerate (an):
        flex=np.linalg.norm(Cs-Cs[-1],axis=1)>= ball_r; k0=curvature(Cs); C0=Z["X0"][r_].astype(float)
        for f in range(len(Z["times"])):
            out[f,j]=100*(np.abs(curvature(C0 + Z["U"][f][r_]) - k0)[flex]).max() * t_arm / 2
    return out

def frame_plan(info, run, a):
    plan = json.loads((cfg.PLANS / f"{a.id}_plan.json").read_text()); pl = fc.axis_plan(plan, info.get("axis_offset_e1e2_mm"))
    return plan, pl, [np.array(pl["frame"][k]) for k in ("centre", "normal", "e1", "e2")]

def in_plan(X, c, n, e1, e2):
    v = X - c; return np.mod(np.arctan2(v @ e2, v @ e1), 2 * np.pi), v @ n, np.hypot(v @ e1, v @ e2)

def geometry_checks(Z,info,run,a,W):
    g=pv.read(run/"mesh" / f"{a.id}_wall_{a.level}.vtu"); ncor=g.n_points; tv=np.asarray(g.point_data["tv_annulus"])==1
    lab = Z["labels"]; wr = np.searchsorted(lab, np.arange(1, ncor + 1)); P0 = g.points.astype(float)
    plan, pl, (c, n, e1, e2) = frame_plan(info, run, a)
    dname = info.get("forcebc", {}).get("device_full") or Path(info["device"]).parent.name; dev = json.loads((run / dname / "device_full.json").read_text())
    surf=g.extract_surface(pass_pointid=True); sid=np.asarray(surf.point_data["vtkOriginalPointIds"])
    def wall_at(k):
        #deformed wall surface at output frame k
        s=surf.copy(); s.points=P0[sid]+Z["U"][k].astype(float)[wr[sid]]; d=vtk.vtkImplicitPolyDataDistance(); d.SetInput(s); return d
    #1 annulus sizing pre / post, planned (02b) vs deformed, same band nodes (fea_common.annulus_sizing, as 14f)
    P1=P0+Z["U"][-1].astype(float)[wr]; sz=fc.annulus_sizing(P0[tv],P1[tv],pl,dev["size_mm"])
    xy = np.c_[sz["r1"] * np.cos(sz["theta"]), sz["r1"] * np.sin(sz["theta"])]; ev = np.linalg.eigvalsh(np.cov((xy - xy.mean(0)).T)); ecc = 100 * (1 - np.sqrt(ev[0] / ev[1]))
    pre, post = sz["pre"], sz["post"]
    add("geometry","annulus perimeter pre - > post",f"{pre['perimeter_mm']:.1f} -> {post['perimeter_mm']:.1f}", "mm", "", "INFO", "TV annulus band nodes, 24 sectors about the cuff axis (14f definition)")
    add("geometry","annulus Dp/Da pre->post", f"{pre['Dp_mm']:.1f}/{pre['Da_mm']:.1f} -> {post['Dp_mm']:.1f}/{post['Da_mm']:.1f}", "mm", "", "INFO", "perimeter- / area-derived diameter")
    add("geometry","annular expansion: perimeter/area", f"{sz['perimeter_stretch_pct']:+.1f} / {sz['area_increase_pct']:+.1f}", "%", "", "INFO", "post-procedural CT definition")
    add("geometry","annulus eccentricity post (1- b/a) | ring SD pre -> post", f"{ecc:.1f} | {sz['r0'].std():.2f} -> {sz['r1'].std():.2f} mm", "%", "", "INFO", "")
    cl=cfg.CLINICAL; o_pre,o_post=sz["oversizing_vs_pre"]["perimeter_derived_pct"],sz["oversizing_vs_post"]["perimeter_derived_pct"]
    add("geometry",f"oversizing planned (02b, {dev['size_mm']} mm vs d_perim)", dev.get("oversizing_pct"), "%", f"clin. {cl['oversizing_range_pct'][0]:g}-{cl['oversizing_range_pct'][1]:g} %", "INFO", cl["source"])
    add("geometry","oversizing vs annulus pre (band nodes) -> vs deformed annulus",f"{o_pre:+.1f} -> {o_post:+.1f}", "%", "", "INFO", "perimeter-derived; < 0 post = the annulus now wraps device + 1 mm leaflet layer")
    geo.update(ring_theta=sz["theta"], ring_r0=sz["r0"], ring_r1=sz["r1"], sizing=dict(pre=pre, post=post, stretch=sz["perimeter_stretch_pct"], area=sz["area_increase_pct"],
               over_pre=sz["oversizing_vs_pre"], over_post=sz["oversizing_vs_post"], planned=dev.get("oversizing_pct"), ecc=ecc, size=dev["size_mm"]))
    # deformed ring height per angle (for landing + contact band)
    th0, h0, _ = in_plan(P0[tv], c, n, e1, e2); _, h1, _ = in_plan(P1[tv], c, n, e1, e2); sec = np.minimum((th0 / (2 * np.pi) * 24).astype(int), 23)
    used = [s for s in range(24) if (sec == s).any()]; rth = np.array([np.median(th0[sec == s]) for s in used]); o_ = np.argsort(rth); rth = rth[o_]
    rz0, rz1 = np.array([np.median(h0[sec == s]) for s in used])[o_], np.array([np.median(h1[sec == s]) for s in used])[o_]
    zr = lambda t, z: np.interp(np.mod(t, 2 * np.pi), rth, z, period=2 * np.pi)
    geo.update(ring_z_theta=rth, ring_z0=rz0, ring_z1=rz1)
    #seal line + contact band: device outer surface  (room skin = leaflet layer / stage-0 envelope) vs the deformed wall, end of hold
    if "skin_nodes" in Z.files:
        drow=np.searchsorted(lab, Z["skin_nodes"]); dlab = "room skin (leaflet layer)"
    else:
        ne=info.get("n_expander_nodes") or dev["n_cuff_nodes"]; drow = np.searchsorted(lab, info["expander_node0"] + 1 + np.arange(ne)); dlab = "driven envelope"
    X=Z["X0"][drow].astype(float)+Z["U"][-1][drow]; d=wall_at(len(Z["times"])-1);gap=np.abs([d.EvaluateFunction(p) for p in X])
    th,h,_=in_plan(X,c,n,e1,e2); b = np.minimum((th / (2 * np.pi) * NBIN).astype(int), NBIN - 1)
    sg, zlo, zhi = np.full(NBIN, np.nan), np.full(NBIN, np.nan), np.full(NBIN, np.nan)
    for j in range(NBIN):
        m = b == j
        if m.any():
            sg[j] = gap[m].min(); t_ = m & (gap <= GATE["seal"])
            if t_.any():
                zlo[j], zhi[j] = h[t_].min(), h[t_].max()
    nab = int(np.nansum(sg > GATE["seal"]))
    add("geometry", "seal line: worst-angle gap | angles above 0.3 mm", f"{np.nanmax(sg):.2f} | {nab} of {NBIN}", "mm", "PVL criterion 0.3 mm", "INFO", f"closest {dlab}-tissue gap per 3 deg, end of hold")
    add("geometry","contact band (gap<0.3 mm): axial extent | median height", f"{np.nanmin(zlo):+.1f}..{np.nanmax(zhi):+.1f} | {np.nanmedian(0.5 * (zlo + zhi)):+.1f}", "mm", "", "INFO", "height along the cuff axis from the annulus plan centre, + = ventricular")
    geo.update(seal_gap=sg, band_lo=zlo, band_hi=zhi, seal_dev=dlab)
    # 3) landing: every anchor ventricular of the DEFORMED annulus (rule), end of hold; planned value (02b) re-measured as a consistency check
    A=anchors(Z,info,run)
    if A is not None:
        an,arm_r,ball_r, (t_arm,E_arm,src)=A; cl_end,cl_plan=[],[]
        for Cs,r_ in an:
            rl=np.full(len(Cs),arm_r); rl[-1]=ball_r; Xe=Z["X0"][r_].astype(float)+Z["U"][-1][r_]
            the, he, _ = in_plan(Xe, c, n, e1, e2); cl_end.append(float(np.min(he - rl - zr(the, rz1))))
            thp, hp, _ = in_plan(Cs, c, n, e1, e2); cl_plan.append(float(np.min(hp - rl - zr(thp, rz0))))
        add("geometry","landing: min anchor clearance ventricular of the DEFORMED annulus", min(cl_end), "mm", "> 0 (all anchors)", ok(min(cl_end) > 0),
                "per anchor:"+",".join(f"{v:.2f}" for v in cl_end) + f" |planned (02b {dev.get('landing_rule') or 'c %g mm' % dev['clearance_mm']}): " + ", ".join(f"{v:.2f}" for v in dev["anchor_planned_clearance_mm"]))
        geo.update(anchor_clear_end=cl_end, anchor_clear_plan_remeasured=cl_plan, anchor_clear_plan_02b=dev["anchor_planned_clearance_mm"], anchor_deg=dev["anchor_angles_deg"])
        eb=anchor_bending(Z,A); geo.update(anchor_bend_pct=eb, anchor_section=src)
        add("anchors","anchor bending strain max: end of hold | peak in run",f"{eb[-1].max():.2f} | {eb.max():.2f}", "%", "reported", "INFO",
            f"|kappa - kappa0| t/2, t {t_arm:.3f} mm ({src}); linear-elastic beam (E_eff): > 0.64 % would transform in the real arm")
        add("anchors","anchor bending stress max: end of hold | peak (E_A x strain)",f"{E_arm*eb[-1].max()/100.0:.0f}| {E_arm*eb.max()/100:.0f}","MPa","reported","INFO","elastic estimate; the real arm plateaus at sL 350 MPa (superelastic nitinol)")
    # 4) crimp start clearance (force BC): crimped room skin vs the wall at the end of the crimp (rule CRIMP_CLEAR)
    if "skin_nodes" in Z.files and "crimp" in W:
        k1 = int(np.argmin(np.abs(Z["times"] - W["crimp"][1]))); Xc = Z["X0"][drow].astype(float) + Z["U"][k1][drow]; d1 = wall_at(k1)
        cw = float(min(abs(d1.EvaluateFunction(p)) for p in Xc)); line = f"crimped room skin -> wall {cw:.2f} mm"
        if A is not None:
            Xa = np.vstack([Z["X0"][r_].astype(float) + Z["U"][k1][r_] for _, r_ in A[0]]); from scipy.spatial import cKDTree
            ca = float(cKDTree(Xa).query(Xc)[0].min() - A[1]); line += f"; -> anchor arms {ca:.2f} mm (anchors already deployed)"
        add("geometry", "crimp: start clearance of the crimped skin to the wall, end of crimp", cw, "mm", f">= {cfg.CRIMP_CLEAR:g} mm", ok(cw >= cfg.CRIMP_CLEAR),
            f"lam {info['forcebc']['lam']:.2f} (device rule); {line}")

def native_checks(Z,info,dep,name,W):
    """native leaflet layer (03l): are the new contact pairs numerically sound, and where do the leaflets end up (geometry only: no stress / strain)"""
    if not nat.present(Z, info):
        return
    g = nat.load(dep, name, Z); M = nat.monitor(Z, dep, name, g, W.get("release", (0.0, 0.0))[0]); te = W["hold"][1] if "hold" in W else float(Z["times"][-1])
    add("leaflets", "wedge mesh: inverted wedges, peak in the run | end of hold", f"{M['inverted_peak']} | {M['inverted_end']}", "n", "= 0 at the end", ok(M["inverted_end"] == 0), f"{g['n']:,} elements ({len(g['idx'].get(12, [])):,} C3D8 + {len(g['idx'].get(13, [])):,} C3D6); V <= 0 = folded element")
    add("leaflets", "wedge volume ratio V/V0 end of hold: min | p1 | wedges below 0.2", f"{M['J_min_end']:.2f} | {M['J_p1_end']:.2f} | {M['crushed_end']}", "", f"min > {nat.J_MIN:g}", ok(M["J_min_end"] > nat.J_MIN), "crushed wedge (same gate as the wall tets)")
    ke, ie, ae = (hist(Z, f"hist_LEAF_{k}") for k in ("ALLKE", "ALLIE", "ALLAE"))
    if ke is not None and ie is not None:
        add("leaflets", "KE/IE LEAF at the end of the hold", 100 * at(ke, te) / at(ie, te), "%", f"< {100 * GATE['ke_end']:g} %", ok(at(ke, te) / at(ie, te) < GATE["ke_end"]), "the leaflets are at rest where the geometry is read")
        if ae is not None:
            add("leaflets", "ALLAE/IE LEAF end of hold", 100 * at(ae, te) / at(ie, te), "%", f"< {100 * GATE['ae_frame']:g} %", ok(at(ae, te) / at(ie, te) < GATE["ae_frame"]), "artificial (hourglass) share of the leaflet strain energy (soft layer: energy is small in absolute terms, shape is what matters)")
    ca, fn = hist(Z, "hist_CAREA_LEAF_S"), hist(Z, "hist_CFNM_LEAF_S")
    if ca is not None and fn is not None:
        t0 = ca[np.argmax(ca[:, 1] > 0), 0] if (ca[:, 1] > 0).any() else float("nan")
        add("leaflets", "contact LEAF_S: first contact | area peak | end of hold", f"{t0:.3f} s | {ca[:, 1].max():.0f} | {at(ca, te):.0f}", "mm2", "", "INFO", "all leaflet pairs (device skin, frame, anchors, balls, wall, self); active from the start of RELEASE")
        add("leaflets", "contact LEAF_S: force magnitude peak | end of hold", f"{fn[:, 1].max():.3g} | {at(fn, te):.3g}", "N", "", "INFO", "CFNM of the pairs")
    if "cp_max_end" in M:
        add("leaflets", "leaflet contact pressure p99 | max end of hold | max in the run", f"{M['cp_p99_end']:.0f} | {M['cp_max_end']:.0f} | {M['cp_max_run']:.0f}", "kPa", "", "INFO", "nodal CPRESS of the leaflet nodes")
    if "pen_leaf_run" in M:
        add("leaflets", "leaflet penetration, max in the run", M["pen_leaf_run"], "mm", f"< {GATE['penetration']:g} mm", ok(M["pen_leaf_run"] < GATE["penetration"]), "COPEN < 0 of the leaflet nodes")
    if "dt_min" in M:
        add("leaflets", "stable increment: start | minimum (time, element)", f"{M['dt_start']:.2g} | {M['dt_min']:.2g} s ({M['dt_min_t']:.3f} s, el. {M['dt_min_elem']}{' = leaflet' if M['dt_min_leaf'] else ''})", "s", "min >= 0.5 start", ok(M["dt_min"] >= 0.5 * M["dt_start"]), "a leaflet wedge that sets the increment slows the whole run")
        add("leaflets", "increments after the release start set by a leaflet element", M["leaf_share"], "%", "", "INFO", "share of the .sta rows whose critical element is a leaflet wedge")
    add("leaflets", "leaflet displacement max, end of hold", M["U_max_end"], "mm", "", "INFO", "largest |U| of any leaflet node")


def counts(Z,info,dep,name):
    f=info.get("forcebc",{})
    add("mesh","wall tets (C3D10M)/nodes",f"{info['n_tets']} / {info['n_nodes']}", "", "", "INFO", "L3 frozen")
    if f and "n_hex" in f:
        add("mesh","frame C3D8R elements/nodes",f"{f['n_hex']} / {f['n_frame_nodes']}", "", "", "INFO", f"h {f['mesh_qc']['h']} mm, {f['mesh_qc']['NL']} layers, {f['mesh_qc']['elements_across_width']:.2f} across the width")
        for k, nm in (("skirt_el", "skirt S4R"), ("skin_el", "room skin SFM3D4R")):
            if k in Z.files:
                add("mesh", f"{nm} elements", len(Z[k]), "", "", "INFO", "")
    add("mesh","anchor B31 nodes (scanned anchors)", len (Z["anc_nodes"]),"","","INFO","")
    dat = dep / f"{name}.dat"; txt = dat.read_text(errors="ignore") if dat.exists() else ""
    g = lambda k: (lambda m: int(m.group(1)) if m else None)(re.search(k + r"\s+(\d+)", txt))
    user, tot, inn, el, var = (g(k) for k in ("NODES DEFINED BY THE USER", "NUMBER OF NODES IS", "INTERNAL NODES GENERATED BY THE PROGRAM", "NUMBER OF ELEMENTS IS", "TOTAL NUMBER OF VARIABLES IN THE MODEL"))
    user = user or f.get("model_nodes_approx")
    if user:
        add("mesh", "model nodes (licence cap 250,000)", user, "", f"< {cfg.MAX_NODES:,}", ok(user < cfg.MAX_NODES), "user-defined nodes (Abaqus .dat)")
    if var:
        add("mesh", "Abaqus problem size: elements | nodes (user + internal)", f"{el:,} | {tot:,} ({user:,} + {inn:,})", "", "", "INFO", "internal = nodes Abaqus creates itself (.dat PROBLEM SIZE)")
        add("mesh","Abaqus variables (DoF + Lagrange multipliers)",var,"","","INFO","explicit cost ~ DoF x increments; the increment is set by the smallest element + mass scaling, not by DoF")
    try:
        sl=fc.solver_log(dep,name);sta=(dep / f"{name}.sta").read_text(errors="ignore"); ws = re.search(r"MAIN \(SEC\)\s*=\s*(\d+)", sta)
        add("mesh","solver: increments | stable dt start / min | added mass",f"{sl['increments']:,} | {sl['dt_start_s']:.2g} / {sl['dt_min_s']:.2g} s | {sl['added_mass_pct']:.3g} %", "", "", "INFO",
            "fixed mass scaling (wall, supports, anchors) + variable on the frame" + (f"; wall time {int(ws.group(1)) / 3600:.1f} h" if ws else ""))
    except Exception as e:
        #.sta missing
        add("mesh", "solver log", None, "", "", "INFO", f"not read ({type(e).__name__})")

def main():
    ap=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id",default="SYN_0001");ap.add_argument("--level",default="L3"); ap.add_argument("--tag",required=True); ap.add_argument("--npz",default="")
    a=ap.parse_args(); run=cfg.RUNS/a.id;  name = f"{a.id}_{a.level}_{a.tag}"; dep = run / f"deploy_{a.level}_{a.tag}"
    Z = NPZ(a.npz or dep / f"{name}_results.npz"); info = json.loads((dep / f"{name}_info.json").read_text())
    dname=info.get("forcebc",{}).get("device_full") or Path(info["device"]).parent.name
    T = np.array(json.loads((run / dname / "device_full.json").read_text())["device_to_world"]); o, ez = T[:3, 3], T[:3, :3] @ np.array([0.0, 0.0, 1.0])
    W = windows(info); print(f"{name}: windows {W}")
    global WINDOW_SETTLE
    WINDOW_SETTLE=0.025*float(info["time"].get("time_scale",1.0)) #settling window stretches with the law's time scale
    energy_checks(Z, W); force_checks(Z,info,o,ez); wall_checks(Z,info); device_checks(Z,info,o,ez); geometry_checks(Z,info,run,a,W); native_checks(Z,info,dep,name,W); counts(Z,info,dep,name)
    post = dep / "post"; post.mkdir(exist_ok=True)
    (post / f"{name}_checks.json").write_text(json.dumps(dict(name=name, device_full=dname, windows=W, rows=rows, geometry=geo), indent=1,
                                                         default=lambda x: x.tolist() if isinstance(x, np.ndarray) else float(x)))
    for r in rows:
        print(f"{r['group']:<13} {r['check']:<62} {str(r['value'] if not isinstance(r['value'], float) else round(r['value'], 3)):>26} {r['unit']:<12} {r['gate']:<12} {r['verdict']}")
    print("FLAGS:", [r["check"] for r in rows if r["verdict"] == "FLAG"] or "none")

if __name__=="__main__":
    main()
    