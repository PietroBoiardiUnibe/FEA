"""
07f_checks_fbc.py -- credibility checks + quantities of interest (QoIs) of ONE run, stage-0 (prescribed) or force-BC, from <name>_results.npz (05f).
Same function for every run, so the two boundary conditions are judged by IDENTICAL definitions (fair comparison).

Usage: python 07f_checks_fbc.py --id SYN_0001 --level L3 --tag cen_hard_ramp0.2_fbc_ct [--npz path]
Reads : runs/<id>/deploy_<level>_<tag>/<name>_results.npz, <name>_info.json, runs/<id>/<device_full folder>/device_full.json (valve axis)
Writes: runs/<id>/deploy_<level>_<tag>/post/<name>_checks.json  (rows = the tables of the run summary) and prints them.

Rows: dict(group, check, value, unit, gate, verdict, note); verdict PASS | FLAG | INFO (reported only, no gate).
QUASI-STATIC EXPLICIT GATES (per part and per phase): KE/IE < 5 % (release, hold), artificial (hourglass) energy ALLAE/IE < 5 % wall, < 10 % frame,
no ALLAE growth after the crimp, total-energy drift < 1 %, settling (last 0.025 s: change < 1 %), penetration < 0.3 mm.
RADIAL FORCE is measured on the WALL side: sum of the radial component of the contact force (CNORMF) on the wall nodes, identical for both BCs;
hoop force = F_r / (2 pi) (Mummert 2013).
"""

import argparse
import json
from pathlib import Path
import numpy as np
import fea_config as cfg

GATE=dict(ke_ie=0.05,ke_end=0.01,ae_wall=0.05,ae_frame=0.10, ae_growth=0.01, etotal=0.01, settle=0.01, settle_mm=0.05,penetration=0.3)
WINDOW_SETTLE=0.025 #s: settling window at the end of hold phase
LE_START=350.0/54440.0  # transformation start strain (sL_S / E_A)
rows=[]

def add(group,check,value,unit="",gate="",verdict="INFO",note=""):
    rows.append(dict(group=group, check=check, value=value if (value is None or isinstance(value, str)) else float(value), unit=unit, gate=gate, verdict=verdict, note=note))

def ok(cond):
    return "PASS" if cond else "FLAG"

def hist(Z,name):
    return Z[name] if name in Z.files else None

def at(h,t):
    return float(np.interp(t, h[:, 0], h[:, 1]))

def windows(info):
    """phase windows on the total-time axis: stage 0 = ramp, hold; force BC = crimp (+ anchors), release, hold."""
    tm=info["time"];ph=tm.get("phases")
    if ph:
        t1=ph["release"][0]
        return dict(crimp=(0.0,t1),release=tuple(ph["release"]),hold=tuple(ph["hold"]))
    return dict(ramp=(0.0,tm["ramp_s"]), hold=(tm["ramp_s"],tm["ramp_s"]+tm["hold_s"]))

def energy_checks(Z,W):
    """KE/IE and ALLAE/IE per part and per phase: ALLAE growth; total-energy drift"""
    for part,gae in (("WALL",GATE["ae_wall"]),("DFRAME",GATE["ae_frame"]),("DSKIRT", GATE["ae_frame"]),("ANC_B",None),("ASM", None)):
        ke,ie,ae=hist(Z,f"hist_{part}_ALLKE"), hist(Z,f"hist_{part}_ALLIE"),hist(Z,f"hist_{part}_ALLAE")
        if ke is None or ie is None:
            continue
        t = ie[:, 0]; keI = np.interp(t, ke[:, 0], ke[:, 1]); meaningful = ie[:, 1] > 0.05 * ie[:, 1].max()      # ratios are meaningless while IE ~ 0
        for ph, (a,b) in W.items():
            m = (t >= a - 1e-12) & (t <= b + 1e-12) & meaningful
            if not m.any():
                continue
            r = keI[m] / ie[m, 1]
            gate=(part=="WALL" and ph in ("ramp","release")) or ph=="hold"  # the device is gated only where QoIs are read: the end of the hold
            why="" if gate else ("crimp: nothing is reported from the crimped state" if ph=="crimp" else "transient by design (crimp 0.1 s + release 0.2 s, mass-scaled frame): device QoIs are read only at the end of the hold, after settling" if part in ("DFRAME","DSKIRT") else 
                                 "prescribed-motion parts (anchors, driven envelope) carry kinetic energy by construction: reported, gated at hold")
            add("quasi-static",f"KE/IE {part} {ph} (max)",100 * r.max(),"%","< 5 %" if gate else "reported",ok(r.max() < GATE["ke_ie"]) if gate else "INFO", why)
            if ph=="hold" and part in ("WALL","DFRAME"):
                add("quasi-static", f"KE/IE {part} at the end of the hold", 100 * r[-1], "%", f"< {100 * GATE['ke_end']:g} %", ok(r[-1] < GATE["ke_end"]), "the state the QoIs are read from is at rest")
        if ae is not None:
            for ph, (a,b) in W.items():
                iE=at(ie,b);aE=at(ae,b)
                if iE>0 and ph in ("crimp","ramp","hold"):
                    add("quasi-static",f"ALLAE/IE {part} end of {ph}", 100 * aE / iE, "%", f"< {100 * gae:g} %" if gae else "reported", ok(aE / iE < gae) if gae else "INFO",
                        "hourglass + distortion control energy / internal energy")
            if gae is not None and "crimp" in W:
                g = (at(ae, W["hold"][1]) - at(ae, W["crimp"][1])) / ie[:, 1].max()
                add("quasi-static", f"ALLAE growth after the crimp {part}", 100 * g, "% of max IE", f"< {100 * GATE['ae_growth']:g} %", ok(g < GATE["ae_growth"]), "no artificial energy added in release + hold")
    et,ie=hist(Z,"hist_ASM_ETOTAL"),hist(Z,"hist_ASM_ALLIE")
    if et is not None and ie is not None:
        d = np.abs(et[:, 1]).max() / ie[:, 1].max()
        add("quasi-static", "total energy balance |ETOTAL| max / IE max", 100 * d, "%", "< 1 %", ok(d < GATE["etotal"]), "energy conservation of the explicit solution")

def wall_force(Z,o,ez):
    """per frame: radial/axial/lateral component of the contact force on the WALL about the valve axis (o,ez)"""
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
    if "cnormf" not in Z.files:  # run written without CFORCE output (old inputs)
        add("QoI","radial force on the wall",None,"N","","INFO","not available: no CFORCE contact output in this run")
        return None
    Fr,Fz,Fl,Fa=wall_force(Z,o,ez)
    add("QoI", "radial force on the wall, end of hold", Fr[-1], "N", "", "INFO", "sum of F.e_r over wall contact nodes about the valve axis (same for every BC)")
    add("QoI", "hoop force, end of hold (F_r / 2 pi)", Fr[-1] / (2 * np.pi), "N", "", "INFO", "Mummert 2013 definition; aortic in-tissue range 6-20 N (plausibility only)")
    add("QoI", "sum of |contact forces| on the wall, end of hold", Fa[-1], "N", "", "INFO", "")
    add("QoI", "net lateral force (asymmetry), end of hold", Fl[-1], "N", "", "INFO", "vector sum in the annular plane = off-centre loading")
    add("QoI", "peak radial force during the run", Fr.max(), "N", "", "INFO", "")
    hold0=t[-1] - WINDOW_SETTLE; m=t>=hold0-1e-12
    if m.sum()>=2:
        s=abs(Fr[-1] - Fr[m][0])/max(abs(Fr[-1]),1e-6)
        add("quasi-static", "settling: radial force change over the last 0.025 s", 100 * s, "%", "< 1 %", ok(s < GATE["settle"]), "a number read at the end of the hold must not still be moving")
    return Fr

def wall_checks(Z,info):
    U=Z["U"][-1][np.searchsorted(Z["labels"],Z["wall_nodes"])];um=np.linalg.norm(U,axis=1)
    add("QoI", "wall displacement |U| median / p99 / max", f"{np.median(um):.2f} / {np.percentile(um, 99):.2f} / {um.max():.2f}", "mm", "", "INFO", "end of hold, all wall nodes")
    if "elem_LE" in Z.files:
        e = Z["elem_LE"][-1]; T = np.zeros((len(e), 3, 3)); T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = e[:, 0], e[:, 1], e[:, 2]
        T[:, 0, 1] = T[:, 1, 0] = e[:, 3]; T[:, 0, 2] = T[:, 2, 0] = e[:, 4]; T[:, 1, 2] = T[:, 2, 1] = e[:, 5]
        le = np.linalg.eigvalsh(T)[:, -1]
        add("QoI","wall max principal log strain median/ p95 / p99", f"{100*np.median(le):.1f}/{100 * np.percentile(le, 95):.1f} / {100 * np.percentile(le, 99):.1f}", "%", "", "INFO", "element averages, end of hold")
    if "cpress" in Z.files:
        p = Z["cpress"][-1][np.isin(Z["cpress_labels"], Z["wall_nodes"])]; add("QoI","wall contact pressure p99 / max (nodal)", f"{1000 * np.percentile(p[p > 0], 99) if (p > 0).any() else 0:.1f} / {1000 * p.max():.1f}", "kPa", "", "INFO", "")
        ca=hist(Z,"hist_CAREA_WALL_INNER")
        if ca is not None:
            add("QoI","wall contact area, end of hold",ca[-1,1],"mm2","","INFO","")
        if "copen_labels" in Z.files:
            pen=max(0.0,-float(Z["copen"][-1].min())); pen_all=max(0.0,-float(Z["copen"].min()))
            add("quasi-static", "max penetration, end of hold",pen,"mm",f"< {GATE['penetration']:g} mm", ok(pen < GATE["penetration"]), "COPEN < 0 of the tracked nodes (stage-0 definition: L3 0.141 mm + U_num 0.093)")
            add("quasi-static", "max penetration, any frame", pen_all, "mm", "reported", "INFO", "transient maxima (e.g. anchor balls pressing on the wall during the ramp)")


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
    add("QoI", "frame equatorial radius, nominal -> end of hold", f"{rn:.2f} -> {re_:.2f}", "mm", "", "INFO", "mean radius of the widest 1-mm band")
    add("QoI", "under-expansion of the frame (1 - r_end / r_nominal)", 100 * (1 - re_ / rn), "%", "", "INFO", "0 = full self-expansion; > 0 = the wall holds the frame back")
    t=Z["times"];ks=np.flatnonzero(t>=t[-1] - WINDOW_SETTLE - 1e-12);band = bins == best
    if len(ks) >= 2:                                                                                       # geometric settling of the frame
        rk = [rad(x0 + Z["U"][k][row])[0][band].mean() for k in ks]
        add("quasi-static", "settling: frame radius change over the last 0.025 s", max(rk) - min(rk), "mm", f"< {GATE['settle_mm']:g} mm",
            ok(max(rk) - min(rk) < GATE["settle_mm"]), "the frame must be at rest where the QoIs are read (damping + inertia forces vanish only at rest)")
    if "drp" in Z.files and len(Z["drp"]):
        n = int(Z["drp"][0]); u1, u2 = hist(Z, f"hist_n{n}_U1"), hist(Z, f"hist_n{n}_U2")
        if u1 is not None and u2 is not None:
            add("QoI", "self-centring: in-plane shift of the delivery node, end", float(np.hypot(u1[-1, 1], u2[-1, 1])), "mm", "", "INFO", "U1-U2 of DRP are free")
    if "RF_rp" in Z.files and Z["RF_rp"].shape[1]:
        rf = np.linalg.norm(Z["RF_rp"], axis=2).sum(1); add("QoI", "crimp force (sum |RF| plates), peak", rf.max(), "N", "", "INFO", "radial reaction on the 12 plates (RRF branch)")

    #sanity check of superelastic behaviour
    if "dev_times" in Z.files and "frame_LEmax" in Z.files:
        dt_=Z["dev_times"];LE=Z["frame_LEmax"]; Sm=Z["frame_Smises"]
        kc,kh=int(np.argmin(np.abs(dt_-t1))),int(np.argmin(np.abs(dt_-t3)))
        a=LE[kc]; add("superelastic","frame LE max principal at crimp end p50/p99/max",f"{100 * np.median(a):.2f} / {100 * np.percentile(a, 99):.2f} / {100 * a.max():.2f}", "%", "p99 < 8 %", ok(np.percentile(a, 99) < 0.08), "recoverable nitinol range ~6-8 % (no plasticity in the model)")
        add("superelastic","frame share transformed / > 6% / > 8% at crimp end",f"{100 * (a > LE_START).mean():.1f} / {100 * (a > 0.06).mean():.1f} / {100 * (a > 0.08).mean():.1f}", "% of elements", "", "INFO", "transformed = LE > sL_S / E_A (0.64 %)")
        b = LE[kh]; air = len(Z["wall_nodes"]) == 0                       # recovery is a gate only for a FREE frame (air); in the heart the wall holds it
        add("superelastic","frame LE after release + hold p99 / max / elements > 1 %", f"{100 * np.percentile(b, 99):.2f} / {100 * b.max():.2f} / {int((b > 0.01).sum())}", "% | % | n",
            "p99 < 1 %" if air else "reported", ok(np.percentile(b, 99) < 0.01) if air else "INFO",
            "recovery: a free frame returns to ~0; residual = locked contact or constraint" if air else "in the heart the frame stays loaded by the wall: strain of the deployed (under-expanded) state")
        tr=b>LE_START
        if tr.any():
            add("superelastic", "frame Mises at end of hold, transformed elements p50 / p99", f"{np.median(Sm[kh][tr]):.0f} / {np.percentile(Sm[kh][tr], 99):.0f}", "MPa", "", "INFO", "compare with the unloading plateau sU 120-152 MPa")


def counts(Z,info):
    f=info.get("forcebc",{})
    add("mesh", "wall tets (C3D10M)/nodes",f"{info['n_tets']} / {info['n_nodes']}", "", "", "INFO", "L3 frozen")
    if f and "n_hex" in f:
        add("mesh", "frame C3D8R elements / nodes", f"{f['n_hex']} / {f['n_frame_nodes']}", "", "", "INFO", f"h {f['mesh_qc']['h']} mm, {f['mesh_qc']['NL']} layers, {f['mesh_qc']['elements_across_width']:.2f} across the width")
        for k, nm in (("skirt_el", "skirt S4R"), ("skin_el", "room skin SFM3D4R")):
            if k in Z.files:
                add("mesh", f"{nm} elements", len(Z[k]), "", "", "INFO", "")
        add("mesh", "model nodes (licence cap 250,000)", f["model_nodes_approx"], "", f"< {cfg.MAX_NODES}", ok(f["model_nodes_approx"] < cfg.MAX_NODES), "translational DoF = 3 x nodes (shell / beam nodes carry 3 more)")
    add("mesh","anchor B31 nodes (scanned anchors)", len (Z["anc_nodes"]),"","","INFO","")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id",default="SYN_0001"); ap.add_argument("--level",default="L3"); ap.add_argument("--tag", required=True); ap.add_argument("--npz",default="")
    a=ap.parse_args(); run =cfg.RUNS/a.id; name = f"{a.id}_{a.level}_{a.tag}"; dep = run / f"deploy_{a.level}_{a.tag}"
    Z = np.load(a.npz or dep / f"{name}_results.npz"); info = json.loads((dep / f"{name}_info.json").read_text())
    dname = info.get("forcebc", {}).get("device_full") or Path(info["device"]).parent.name              # 02b output folder = valve axis of this run
    T = np.array(json.loads((run / dname / "device_full.json").read_text())["device_to_world"]); o, ez = T[:3, 3], T[:3, :3] @ np.array([0.0, 0.0, 1.0])
    W = windows(info); print(f"{name}: windows {W}")
    energy_checks(Z, W); force_checks(Z, info, o, ez); wall_checks(Z, info); device_checks(Z, info, o, ez); counts(Z, info)
    post = dep / "post"; post.mkdir(exist_ok=True); (post / f"{name}_checks.json").write_text(json.dumps(dict(name=name, device_full=dname, windows=W, rows=rows), indent=1, default=float))
    for r in rows:
        print(f"{r['group']:<13} {r['check']:<62} {str(r['value'] if not isinstance(r['value'], float) else round(r['value'], 3)):>26} {r['unit']:<12} {r['gate']:<12} {r['verdict']}")
    print("FLAGS:", [r["check"] for r in rows if r["verdict"] == "FLAG"] or "none")

if __name__=="__main__":
    main()

    