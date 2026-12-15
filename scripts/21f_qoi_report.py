"""
QoIs report (PDF): the exhaustive technical companion of the run summary PNG produced by earlier script 16, these results complement the
ParaView animations which are there to support visual interpretation.
Time histories of each monitored quantity from FEA simulations is reported and variables that interact are superimposed on the same y axis
to enhance clarity of interpretation from a biomechanical perspective.

ONE run   : python 21f_qoi_report.py --tags cen_hard_ramp0.2_fbc_ct                         -> deploy_<level>_<tag>/post/<name>_report.pdf
COMPARISON: python 21f_qoi_report.py --tags <ref> <a> <b> ... --labels ... --out 02_sensitivity --stem sensitivity

> compare_stage1/<out>/<stem>_report.pdf
            (sensitivity sweeps, BC comparison, UQ laws: colour = run, line style = quantity; the first tag is the reference)
Reads : <name>_results.npz (05f), <name>_info.json, post/<name>_checks.json (07f: run it first), device_full.json, anchors_beam.npz
Pages : checks table | energy balance + quasi-static | contact mechanics | nitinol frame (superelastic) | crimp + self-expansion | wall | anchors
Units : mm, N, MPa, mJ (= N mm), s (Abaqus model units); contact pressure + wall stress in kPa.
"""
import argparse
import importlib.util
import json
import textwrap
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import fea_config as cfg
import native_post as nat

spec = importlib.util.spec_from_file_location("chk", Path(__file__).with_name("07f_checks_fbc.py")); chk = importlib.util.module_from_spec(spec); spec.loader.exec_module(chk)

INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
QCOL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7b5ea7", "#52514e"]       # one run: colour = quantity
RCOL = ["#0b0b0b", "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7b5ea7"]       # comparison: colour = run (reference black)
LS = ["-", "--", ":", "-."]
PHASE_COL = dict(crimp="#f2f1ec", ramp="#f2f1ec", release="#f7f6f2", hold="#eaf2fc")
VCOL = dict(PASS="#e3f1e3", FLAG="#fde9d9", INFO="white")
NI=cfg.NITI_SE

def h(Z,k):
    a=chk.hist(Z,k); return None if a is None else (a[:,0],a[:,1])

def pct(t,M,q):
    return t, np.array([np.percentile(m,q) if q!= "max" else m.max() for m in M])

def series(run,tag,a):
    """every monitored time series of one run: name -> (t,y)"""
    name= f"{a.id}_{a.level}_{tag}"; dep = run / f"deploy_{a.level}_{tag}"
    Z=chk.NPZ(dep/f"{name}_results.npz"); info=json.loads((dep/f"{name}_info.json").read_text())
    C=json.loads((dep/"post"/f"{name}_checks.json").read_text()); dev=json.loads((run / C["device_full"] / "device_full.json").read_text())
    T_=np.array(dev["device_to_world"]); o,ez=T_[:3,3],T_[:3, :3] @ np.array([0.0, 0.0, 1.0]); S = {}; t = Z["times"]; lab = Z["labels"]
    for k,nm in (("ALLIE","E_IE"),("ALLKE","E_KE"),("ALLAE","E_AE"),("ALLVD","E_VD"),("ALLWK","E_WK"),("ETOTAL","E_ET")):
        if h(Z,f"hist_ASM_{k}"): S[nm]=h(Z,f"hist_ASM_{k}")
    for p in ("WALL","DFRAME","ANC_B"):
        ke,ie,ae=h(Z,f"hist_{p}_ALLKE"),h(Z,f"hist_{p}_ALLIE"),h(Z,f"hist_{p}_ALLAE")
        if ie:
            m=ie[1]>0.05*ie[1].max(); S[f"IE_{p}"]=ie
            if ke: S[f"KEIE_{p}"]=(ie[0][m],100*np.interp(ie[0][m],*ke)/ie[1][m])
            if ae: S[f"AEIE_{p}"] = (ie[0][m], 100 * np.interp(ie[0][m], *ae) / (np.maximum.accumulate(ie[1]) if p == "DFRAME" else ie[1])[m])
    for k in ("ALLSE","ALLPD","ALLAE","ALLVD","ALLKE"):
        if h(Z,f"hist_DFRAME_{k}"): S[f"f{k}"]=h(Z,f"hist_DFRAME_{k}")
    for k in ("ALLKE","ALLVD"):
        if h(Z, f"hist_ANC_B_{k}"): S[f"a{k}"] = h(Z, f"hist_ANC_B_{k}")
    if "frame_EMSF" in Z.files:
        S["ms_frame_med"],S["ms_frame_max"]=pct(Z["dev_times"], Z["frame_EMSF"], 50), pct(Z["dev_times"], Z["frame_EMSF"], "max")
    if "elem_EMSF" in Z.files:
        S["ms_wall_max"] = pct(Z["elem_times"], Z["elem_EMSF"][..., 0], "max")

    #contact mechanics
    if "cnormf" in Z.files:
        Fr,Fz,Fl,Fa=chk.wall_force(Z,o,ez); S.update(F_r=(t,Fr),F_sum=(t,Fa),F_lat=(t,Fl),F_ax=(t,Fz))
    for s_,nm in (("WALL_INNER","CA_wall"),("DSKIN_S","CA_skin")):
        if h(Z, f"hist_CAREA_{s_}"): S[nm] = h(Z, f"hist_CAREA_{s_}")
    if "copen" in Z.files:
        S["pen"]=(t,np.maximum(0,-Z["copen"].min(1)))
    if "cpress" in Z.files:
        P=1000* Z["cpress"][:,np.isin(Z["cpress_labels"],Z["wall_nodes"])]
        S["cp_p99"] = (t, np.array([np.percentile(p[p > 0], 99) if (p > 0).any() else 0 for p in P])); S["cp_max"] = (t, P.max(1))
        
    #wall
    wr=np.searchsorted(lab,Z["wall_nodes"]); um=np.linalg.norm(Z["U"][:,wr],axis=2)
    for q in (50,95,99,"max"): S[f"wU_{q}"]=pct(t,um,q)
    if "elem_LE" in Z.files:
        le=[100*chk.le_max(e) for e in Z["elem_LE"]]; vm=[1000*chk.mises(s.astype(float)) for s in Z["elem_S"]]
        for q in (50,95,99): S[f"wLE_{q}"]=pct(Z["elem_times"],le,q)
        for q in (50,99): S[f"wS_{q}"]=pct(Z["elem_times"],vm,q)
    #nitinol frame
    if "frame_LEmax" in Z.files:
        dt_=Z["dev_times"]; L=100*Z["frame_LEmax"];M=Z["frame_Smises"]
        for q in(50,99,"max"): S[f"fLE_{q}"], S[f"fS_{q}"] = pct(dt_, L, q), pct(dt_, M, q)
        S["f_tr"]=(dt_,100*(L>100*chk.LE_START).mean(1)); S["f_6"] = (dt_, 100 * (L > 6).mean(1))
    if "frame_nodes" in Z.files:
        fr=np.searchsorted(lab,Z["frame_nodes"]);x0=Z["X0"][fr].astype(float); v=x0-o; z=v @ ez; r0=np.linalg.norm(v-np.outer(z,ez),axis=1)
        b = np.floor(z).astype(int); best = max(set(b), key=lambda q: r0[b == q].mean() if (b == q).sum() > 50 else 0); band = fr[b == best]
        rr = []
        for k in range(len(t)):
            v=Z["X0"][band].astype(float) + Z["U"][k][band] - o; rr.append(np.linalg.norm(v-np.outer(v@ez,ez),axis=1).mean())
        S["frame_r"]=(t,np.array(rr))
    if "plate_rp" in Z.files and len(Z["plate_rp"]) and h(Z, f"hist_n{int(Z['plate_rp'][0])}_RF1"):
        F, R_ = 0, []
        for p in Z["plate_rp"]:
            p = int(p); F = F + np.linalg.norm([h(Z, f"hist_n{p}_RF{i}")[1] for i in (1, 2, 3)], axis=0)
            x = Z["X0"][np.searchsorted(lab, p)].astype(float) + np.stack([h(Z, f"hist_n{p}_U{i}")[1] for i in (1, 2, 3)], 1) - o
            R_.append(np.linalg.norm(x - np.outer(x @ ez, ez), axis=1))
        th = h(Z, f"hist_n{int(Z['plate_rp'][0])}_RF1")[0]; S["plate_F"] = (th, F); S["plate_r"] = (th, np.mean(R_, 0))
    if "drp" in Z.files and len(Z["drp"]) and h(Z, f"hist_n{int(Z['drp'][0])}_U1"):
        n = int(Z["drp"][0]); u1, u2 = h(Z, f"hist_n{n}_U1"), h(Z, f"hist_n{n}_U2"); S["drp"] = (u1[0], np.hypot(u1[1], u2[1]))
    #anchors
    A=chk.anchors(Z,info,run)
    if A is not None:
        eb=chk.anchor_bending(Z,A); S["anc_max"]=(t,eb.max(1)); S["anc_sig"]=(t,A[3][1]*eb.max(1)/100)
        for j in range(eb.shape[1]): S[f"anc_{j}"] = (t, eb[:, j])
    if nat.present(Z,info):
        S.update(nat.series(Z, dep, name, nat.load(dep, name, Z)))
    s_t = float(info["time"].get("time_scale", 1.0))                       # law time stretch: compare runs on t / s (same phase positions)
    S = {k: (np.asarray(v[0]) / s_t, v[1]) for k, v in S.items()}
    return dict(tag=tag, name=name, S=S, rows=C["rows"], W={k: (v[0] / s_t, v[1] / s_t) for k, v in C["windows"].items()}, info=info)

PAGES = [
    ("Energy balance + quasi-static explicit", [
        ("whole model energies", "energy (mJ)", [("E_IE", "internal ALLIE"), ("E_KE", "kinetic ALLKE"), ("E_AE", "artificial ALLAE"), ("E_VD", "viscous ALLVD"), ("E_WK", "external work ALLWK"), ("E_ET", "balance ETOTAL")], [], False),
        ("kinetic / internal energy per part (gates)", "KE / IE (%)", [("KEIE_WALL", "wall"), ("KEIE_DFRAME", "frame"), ("KEIE_ANC_B", "anchors"), ("KEIE_LEAF", "leaflets")], [(5, "5 % (release, hold)"), (1, "1 % end of hold")], True),
        ("hourglass / internal energy per part (frame / peak IE)", "ALLAE / IE (%)", [("AEIE_WALL", "wall"), ("AEIE_DFRAME", "frame"), ("AEIE_ANC_B", "anchors"), ("AEIE_LEAF", "leaflets")], [(5, "wall 5 %"), (10, "frame 10 %")], False),
        ("mass scaling factor (EMSF: scaled / physical mass)", "factor (-)", [("ms_frame_med", "frame median"), ("ms_frame_max", "frame max"), ("ms_wall_max", "wall max")], [], True)]),
    ("Contact mechanics (device - tissue)", [
        ("forces on the wall (contact, CFORCE)", "force (N)", [("F_r", "radial F.e_r"), ("F_sum", "sum |F|"), ("F_lat", "net lateral"), ("F_ax", "net axial (+ ventricular)")], [], False),
        ("contact area", "area (mm2)", [("CA_wall", "wall inner surface"), ("CA_skin", "room skin"), ("CA_leaf", "native leaflets (LEAF_S)")], [], False),
        ("penetration (tracked contact nodes)", "max penetration (mm)", [("pen", "max over nodes")], [(0.3, "gate 0.3 mm"), (0.54, "physical tolerance 0.54 mm (room-strut gap)")], False),
        ("contact pressure on the wall", "pressure (kPa)", [("cp_p99", "p99 (contact nodes)"), ("cp_max", "max")], [], False)]),
    ("Nitinol frame: superelastic sanity (Auricchio-Taylor, Boxwell 2026 Table 2)", [
        ("max principal log strain", "strain (%)", [("fLE_50", "p50"), ("fLE_99", "p99"), ("fLE_max", "max")], [(100 * chk.LE_START, "transformation start 0.64 %"), (6, "6 %"), (8, "8 % recoverable limit")], False),
        ("von Mises stress", "stress (MPa)", [("fS_50", "p50"), ("fS_99", "p99"), ("fS_max", "max")], [(NI["sL_S"], f"loading plateau {NI['sL_S']:g}-{NI['sL_E']:g}"), (NI["sU_S"], f"unloading {NI['sU_E']:g}-{NI['sU_S']:g}")], False),
        ("transformed share of the frame", "elements (%)", [("f_tr", "LE > 0.64 % (transformed)"), ("f_6", "LE > 6 %")], [], False),
        ("frame energies: ALLIE = ALLSE + ALLPD + ALLAE (superelastic split: ALLPD = transformation part, falls on reverse transformation; ALLSE can be < 0)", "energy (mJ)", [("IE_DFRAME", "internal ALLIE (physical total)"), ("fALLSE", "ALLSE"), ("fALLPD", "ALLPD (transformation)"), ("fALLAE", "hourglass ALLAE"), ("fALLVD", "viscous ALLVD"), ("fALLKE", "kinetic ALLKE")], [], False)]),
    ("Crimp + self-expansion (force BC)", [
        ("radii: crimp plates and frame widest band", "radius (mm)", [("plate_r", "plates (mean)"), ("frame_r", "frame widest band (mean)")], [], False),
        ("crimp force on the 12 plates (RRF = crimp, loading; COF = self-expansion, unloading)", "force (N)", [("plate_F", "sum |RF| plates")], [], False),
        ("CRIMP CURVE: plate force vs plate diameter", "force (N)", [("@crimp", "")], [], False),
        ("self-centring: in-plane shift of the delivery node", "shift (mm)", [("drp", "|U1, U2| delivery node")], [], False)]),
    ("Wall (tissue, placeholder law: relative use; UQ on the law)", [
        ("displacement", "|U| (mm)", [("wU_50", "p50"), ("wU_95", "p95"), ("wU_99", "p99"), ("wU_max", "max")], [], False),
        ("max principal log strain (element average)", "strain (%)", [("wLE_50", "p50"), ("wLE_95", "p95"), ("wLE_99", "p99")], [], False),
        ("von Mises stress", "stress (kPa)", [("wS_50", "p50"), ("wS_99", "p99")], [], False),
        ("wall energies", "energy (mJ)", [("IE_WALL", "internal ALLIE")], [], False)]),
    ("Anchors (B31 beams, measured section; strain = |kappa - kappa0| t / 2)", [
        ("bending strain per anchor (max over the flexible arm)", "strain (%)", [("anc_*", "")], [(100 * chk.LE_START, "0.64 % (real arm would transform)")], False),
        ("max bending strain + elastic stress estimate", "strain (%)", [("anc_max", "max over anchors")], [(100 * chk.LE_START, "0.64 %")], False),
        ("bending stress estimate E_A x strain (elastic beam)", "stress (MPa)", [("anc_sig", "max over anchors")], [(NI["sL_S"], "real arm plateaus at 350 MPa")], False),
        ("anchor energies", "energy (mJ)", [("IE_ANC_B", "internal"), ("aALLKE", "kinetic"), ("aALLVD", "viscous")], [], False)])]

def phases(ax,W):
    for ph,(a,b) in W.items():
        ax.axvspan(a,b,color=PHASE_COL.get(ph,"white"),zorder=0,lw=0)
        ax.text((a + b) / 2, 1.0, ph, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5, color=MUTED)

LEAF_PAGE = ("Native leaflets (03l layer: contact monitoring + wedge shape; geometry only, no stress / strain)", [
    ("leaflet energies", "energy (mJ)", [("IE_LEAF", "internal ALLIE"), ("LEAF_AE", "artificial ALLAE (hourglass)"), ("LEAF_VD", "viscous ALLVD"), ("LEAF_KE", "kinetic ALLKE")], [], False),
    ("contact area on the leaflets (all pairs, LEAF_S)", "area (mm2)", [("CA_leaf", "CAREA LEAF_S")], [], False),
    ("contact pressure on the leaflet nodes", "pressure (kPa)", [("cp_leaf_p99", "p99 (contact nodes)"), ("cp_leaf_max", "max")], [], False),
    ("wedge shape: smallest volume ratio V / V0 (one bad wedge is enough)", "V / V0 (-)", [("LEAF_Jmin", "min over the wedges")], [(nat.J_MIN, "0.2 crushed"), (0.0, "0 = inverted")], False)])


def panel(ax,spec,runs,labels):
    ttl, yl, keys, refs, log = spec; cmp_ = len(runs) > 1; any_ = False
    if keys[0][0] != "@crimp":
        phases(ax, runs[0]["W"])
    for j, R in enumerate(runs):
        S = R["S"]; kk = keys if not cmp_ else keys[:2]          # comparison: the 2 leading quantities per panel (colour = run, style = quantity)
        if keys[0][0] == "anc_*":
            kk = [(k, k.replace("anc_", "anchor ")) for k in S if k.startswith("anc_") and k[4:].isdigit()] if not cmp_ else [("anc_max", "max over anchors")]
        if keys[0][0] == "@crimp":
            if "plate_F" in S:
                (tf, F), (_, r) = S["plate_F"], S["plate_r"]; W = R["W"]; c_ = tf <= W.get("crimp", (0, 0))[1] + 1e-9
                ax.plot(2 * r[c_], F[c_], color=RCOL[j] if cmp_ else QCOL[0], lw=1.4, label=(labels[j] + ": " if cmp_ else "") + "crimp: RRF (loading)")
                ax.plot(2 * r[~c_], F[~c_], color=RCOL[j] if cmp_ else QCOL[1], lw=1.4, ls="--", label=(labels[j] + ": " if cmp_ else "") + "release: COF (unloading)")
                ax.set_xlabel("plate diameter (mm)"); ax.invert_xaxis() if j == 0 else None; any_ = True
            continue
        for i, (k, lab_) in enumerate(kk):
            if k not in S:
                continue
            t, y = S[k]; c = RCOL[j % len(RCOL)] if cmp_ else QCOL[i % len(QCOL)]; ls = LS[i % len(LS)] if cmp_ else "-"
            (ax.semilogy if log else ax.plot)(t, np.maximum(y, 1e-6) if log else y, color=c, ls=ls, lw=1.3, label=f"{labels[j]}: {lab_}" if cmp_ else lab_); any_ = True
    for y, txt in refs:
        ax.axhline(y, color=INK2, lw=0.8, ls=(0, (4, 3))); ax.text(ax.get_xlim()[0], y, " " + txt, fontsize=6.5, color=INK2, va="bottom")
    if keys[0][0] != "@crimp":
        ax.set_xlabel("normalised time t / s (s;  s = time scale of the wall law)")
    ax.set_ylabel(yl, fontsize=8); ax.set_title(textwrap.fill(ttl, 95), loc="left", fontsize=9, color=INK, pad=12); ax.grid(color=GRID, lw=0.5); ax.tick_params(labelsize=7)
    if any_:
        ax.legend(frameon=False, fontsize=6.3, ncol=2 if cmp_ else 1, loc="best")
    else:
        ax.text(0.5, 0.5, "n/a for this run type", transform=ax.transAxes, ha="center", color=MUTED)

def table_pages(pdf,runs,labels,title):
    """single run : check | value | unit | gate | verdict | note;   comparison: check | value per run (! = FLAG)"""
    keys=list(dict.fromkeys(r["check"] for R in runs for r in R["rows"])); per=46
    for p0 in range(0,len(keys),per):
        fig = plt.figure(figsize=(16.5, 11.7)); ax = fig.add_axes([0.02, 0.02, 0.96, 0.9]); ax.axis("off")
        fig.text(0.02, 0.965, title + (f"  (table {p0 // per + 1})" if len(keys) > per else ""), fontsize=13, weight="bold")
        cells, colors = [], []
        for k in keys[p0:p0 + per]:
            rs = [next((r for r in R["rows"] if r["check"] == k), None) for R in runs]
            fmt = lambda r: "-" if r is None or r["value"] is None else (r["value"] if isinstance(r["value"], str) else f"{r['value']:.4g}" if abs(r["value"]) < 1e5 else f"{r['value']:,.0f}")
            if len(runs) == 1:
                r = rs[0]; cells.append([textwrap.shorten(k, 66), fmt(r), r["unit"], r["gate"], r["verdict"], textwrap.shorten(r["note"], 70)]); colors.append(["white"] * 4 + [VCOL[r["verdict"]], "white"])
            else:
                u = next((r["unit"] for r in rs if r), ""); g = next((r["gate"] for r in rs if r), "")
                cells.append([textwrap.shorten(k, 62), u, g] + [fmt(r) + (" !" if r and r["verdict"] == "FLAG" else "") for r in rs])
                colors.append(["white"] * 3 + [VCOL[r["verdict"]] if r else "white" for r in rs])
        cols = ["check / quantity", "value", "unit", "gate", "verdict", "note"] if len(runs) == 1 else ["check / quantity", "unit", "gate"] + labels
        cw = [0.33, 0.12, 0.07, 0.08, 0.05, 0.35] if len(runs) == 1 else [0.34, 0.07, 0.09] + [0.5 / len(runs)] * len(runs)
        T = ax.table(cellText=cells, colLabels=cols, cellColours=colors, colWidths=cw, loc="upper left", cellLoc="left", colLoc="left")
        T.auto_set_font_size(False); T.set_fontsize(6.9); T.scale(1, 1.18)
        for (i, j), c in T.get_celld().items():
            c.set_edgecolor(GRID); c.set_linewidth(0.5)
            if i == 0: c.set_text_props(weight="bold"); c.set_facecolor("#f2f1ec")
        pdf.savefig(fig); plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id",default="SYN_0001");ap.add_argument("--level",default="L3"); ap.add_argument("--tags",nargs="+",required=True)
    ap.add_argument("--labels",nargs="+",default=None);ap.add_argument("--out",default=""); ap.add_argument("--stem",default="comparison")
    a=ap.parse_args(); run=cfg.RUNS/a.id; labels=a.labels or a.tags
    runs = [series(run, t, a) for t in a.tags]
    if len(runs) == 1:
        R = runs[0]; path = run / f"deploy_{a.level}_{a.tags[0]}" / "post" / f"{R['name']}_report.pdf"; ttl = f"{R['name']}: credibility checks + QoIs (07f), end of hold"
    else:
        path = run / "compare_stage1" / (a.out or "comparison") / f"{a.stem}_report.pdf"; path.parent.mkdir(parents=True, exist_ok=True)
    ttl=f"{a.id}: {a.stem.replace('_',' ')} (reference: {labels[0]}; ! = FLAG)"
    with PdfPages(path) as pdf:
        table_pages(pdf,runs,labels,ttl)
        for head,specs in PAGES + ([LEAF_PAGE] if any("IE_LEAF" in R["S"] for R in runs) else []):
            fig, axs = plt.subplots(2, 2, figsize=(16.5, 11.7)); fig.suptitle(head + ("" if len(runs) == 1 else f"   |   {', '.join(labels)}"), x=0.02, ha="left", fontsize=13, weight="bold")
            for ax,sp in zip(axs.flat, specs):
                panel(ax,sp,runs,labels)
            fig.tight_layout(rect=(0,0,1,0.95)); pdf.savefig(fig); plt.close(fig)
    print("wrote",path)

if __name__=="__main__":
    main()

    


