"""
ONE summary PNG per run  (stage-0 prescribed BC, force BC, sensitivity or UQ run), in the style of the stage-0 summary (06): every panel title
states the finding. Essentials only; the exhaustive table + time histories are in the per-run PDF (21f), every number in post/<name>_checks.json.

Usage: python 16f_run_summary.py --id SYN_0001 --level L3 --tag cen_hard_ramp0.2_fbc_ct [--npz path]
Reads : deploy_<level>_<tag>/<name>_results.npz + _info.json, post/<name>_checks.json (07f: run it first)
Writes: deploy_<level>_<tag>/post/<name>_summary.png

Panels: (A) TV annulus ring before and after device implantation (B) Quasi-static: KE/IE per part and gates 
(C) hourglass ALLAE/IE per part and gates  (D) clinical sizing (plausibility vs Penta 2025)      (E) seal line: closest device-tissue gap per angle (PVL criterion), anchors marked
(F) contact band + deformed annulus + anchor landing (G) Device -> wall force + Penetration over time  (H) key numbers + model size (DoF)
Every QoI is read at the end of the HOLD settling phase (frame and wall both at rest) 
"""
import argparse
import importlib.util
import json
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import textwrap
import numpy as np
import fea_config as cfg

spec = importlib.util.spec_from_file_location("chk", Path(__file__).with_name("07f_checks_fbc.py")); chk = importlib.util.module_from_spec(spec); spec.loader.exec_module(chk)


SURFACE, INK, INK2, MUTED, GRID, BASE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, GOLD, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#c0392b"
PART_COL = dict(WALL=BLUE, DFRAME=ORANGE, ANC_B=AQUA, LEAF=GOLD, ASM=MUTED)
PHASE_COL = dict(crimp="#f2f1ec", ramp="#f2f1ec", release="#f7f6f2", hold="#eaf2fc")

def style(ax):
    for s in ("top","right"):
        ax.spines[s].set_visible(False)
    for s in ("left","bottom"):
        ax.spines[s].set_color(BASE)
    ax.tick_params(colors=MUTED, labelsize=8, length=3); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_facecolor(SURFACE)

def title(ax,head,sub):
    ax.set_title(head + "\n" + textwrap.fill(sub,62), loc="left", color=INK,fontsize=9.5)

def phases(ax, W):
    for ph, (a, b) in W.items():
        ax.axvspan(a, b, color=PHASE_COL.get(ph, "white"), zorder=0, lw=0)
        ax.text((a + b) / 2, 0.985, ph, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, color=MUTED)

def val(R,start,i=0):
    """value of the first 07f row whose check starts with `start` (i-th number inside a string value); None if absent """
    r = next((r for r in R if r["check"].startswith(start)), None)
    if r is None or r["value"] is None:
        return None
    if not isinstance(r["value"], str):
        return r["value"] if i == 0 else None
    x = re.findall(r"[-+]?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?", r["value"]); return float(x[i].replace(",", "")) if len(x) > i else None

def row(R,start):
    return next((r for r in R if r["check"].startswith(start)),None)

def ratio(Z,num,den):
    a,b=chk.hist(Z,num),chk.hist(Z,den)
    if a is None or b is None:
        return None, None
    m = b[:, 1] > 0.05 * b[:, 1].max(); return b[m, 0], 100 * np.interp(b[m, 0], a[:, 0], a[:, 1]) / b[m, 1]

def main():
    ap=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id",default="SYN_0001"); ap.add_argument("--level",default="L3");ap.add_argument("--tag",required=True); ap.add_argument("--npz",default="")
    a = ap.parse_args(); run = cfg.RUNS / a.id; name = f"{a.id}_{a.level}_{a.tag}"; dep = run / f"deploy_{a.level}_{a.tag}"
    Z = chk.NPZ(a.npz or dep / f"{name}_results.npz"); info = json.loads((dep / f"{name}_info.json").read_text())
    C= json.loads((dep/"post" / f"{name}_checks.json").read_text()); R,W,G=C["rows"],{k: tuple(v) for k, v in C["windows"].items()}, C.get("geometry", {})
    fb = info.get("forcebc", {}); mat = info.get("material", {}); sup = info.get("support", {})
    dev = json.loads((run / C["device_full"] / "device_full.json").read_text())
    T_ = np.array(dev["device_to_world"]); o, ez = T_[:3, 3], T_[:3, :3] @ np.array([0.0, 0.0, 1.0])
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig = plt.figure(figsize=(21, 11.2), facecolor=SURFACE); gs = fig.add_gridspec(2, 4, top=0.80, bottom=0.11, left=0.04, right=0.985, hspace=0.62, wspace=0.30)

    #----header, identity model size and verdict
    bc="Force BC: plate crimp + superelastic self-expansion recoil" if fb else "STAGE-0 BC prescribed displacement: envelope driven to the nominal shape"
    idl=(f"{bc}| {dev['device']} {dev['size_mm']} mm (s {dev['scale']:g})" + (f",{fb['mesh']}, crimp ratio {fb['lam']:.2f}" if fb else "")
         +f", landing {('c %g mm' % dev['clearance_mm']) if dev.get('clearance_mm') is not None else 'capture'} | Wall L3 C3D10M {mat.get('name','?')} ({mat.get('model', '?')}), supports k x{sup.get('k_scale', 1.0):g}, "
           f"frame-wall mu {fb.get('mu_wall', info.get('friction', 0.0)):g}, hard contact, anchors E_eff {info.get('anchor_model', {}).get('E_eff_MPa', float('nan')):.0f} MPa")
    size=row(R,"Abaqus problem size"); var=val(R,"Abaqus variables")
    size_txt = (lambda e, n_: f"model: {e.strip()} elements, {n_.strip()} nodes (user + internal), {var:,.0f} variables (DoF)")(*size["value"].split("|")) if size and var else ""
    flags = [r["check"] for r in R if r["verdict"] == "FLAG"]
    fig.text(0.012, 0.985, name, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 0.958, idl + "\n" + "phases: " + ", ".join(f"{k} {v[0]:.3g}-{v[1]:.3g} s" for k, v in W.items()) + "   |   QoIs read at the END OF THE HOLD   |   " + size_txt,
             fontsize=8.6, color=INK2, va="top", linespacing=1.5)
    fig.text(0.012, 0.895, ("ALL GATES PASS" if not flags else f"! {len(flags)} FLAG(S): " + "; ".join(flags)), fontsize=9.5, color=INK, va="top",
             bbox=dict(boxstyle="round,pad=0.35", fc="#e3f1e3" if not flags else "#fde9d9", ec=GRID))

    # (A) TV annulus before/after vs the device
    ax = fig.add_subplot(gs[0, 0]); style(ax)
    if "ring_theta" in G:
        th=np.degrees(G["ring_theta"]); o_=np.argsort(th); r0,r1=np.array(G["ring_r0"]),np.array(G["ring_r1"])
        ax.plot(th[o_], r0[o_], color=MUTED, lw=1.6, ls="--", label="annulus before"); ax.plot(th[o_], r1[o_], color=BLUE, lw=2, label="annulus after")
        ax.axhline(dev["expander_r_widest_mm"], color=ORANGE, lw=1.4, label=f"device + leaflet layer, nominal {dev['expander_r_widest_mm']:.2f} mm")
        for d_ in dev["anchor_angles_deg"]:
            ax.axvline(d_, color=AQUA, lw=0.8, ls=":", zorder=0)
        ax.set(xlim=(0, 360), xlabel="angle about the cuff axis (deg)   (dotted = anchors)", ylabel="annulus radius (mm)"); ax.set_xticks(range(0, 361, 90))
        ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
        sz = G["sizing"]; title(ax, "The annulus is reshaped by the device", f"out-of-roundness SD {r0.std():.2f} -> {r1.std():.2f} mm; perimeter {sz['stretch']:+.1f} %, area {sz['area']:+.1f} %")

    # (B) KE/IE per part
    ax = fig.add_subplot(gs[0, 1]); style(ax); phases(ax, W)
    for part,c in PART_COL.items():
        t,r=ratio(Z,f"hist_{part}_ALLKE",f"hist_{part}_ALLIE")
        if t is not None:
            ax.semilogy(t, r, color=c, lw=1.4, label=part)
        ax.axhline(5, color=INK2, lw=1, ls="--"); ax.text(ax.get_xlim()[1], 5.4, "5 % gate (release, hold)", fontsize=7.5, color=INK2, ha="right", va="bottom")
    ax.set(xlabel="total time (s)", ylabel="kinetic / internal energy (%)"); ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower left")
    kw, kf = val(R, "KE/IE WALL at the end"), val(R, "KE/IE DFRAME at the end")
    title(ax, "Quasi-static: kinetic energy negligible at rest", f"end of hold: wall {kw:.2g} %" + (f", frame {kf:.2g} %" if kf is not None else "") + " (gate 1 %)")

    # (C) hourglass ALLAE/IE per part control
    ax=fig.add_subplot(gs[0,2]);style(ax);phases(ax,W)
    for part,c in PART_COL.items():
        ae,ie=chk.hist(Z,f"hist_{part}_ALLAE"), chk.hist(Z, f"hist_{part}_ALLIE")
        if ae is None or ie is None or part=="ASM":
            continue
        m = ie[:, 1] > 0.05 * ie[:, 1].max(); den = np.maximum.accumulate(ie[:, 1]) if part == "DFRAME" else ie[:, 1]
        ax.plot(ie[m, 0], 100 * np.interp(ie[m, 0], ae[:, 0], ae[:, 1]) / den[m], color=c, lw=1.6, label=part + (" (/ peak IE)" if part == "DFRAME" else ""))
    for gte, lab_ in ((5, "wall 5 %"), (10, "frame 10 %")):
        ax.axhline(gte, color=INK2, lw=1, ls="--"); ax.text(ax.get_xlim()[1], gte + 0.15, lab_ + " ", fontsize=7.5, va="bottom", ha="right", color=INK2)
    ax.set(xlabel="total time (s)", ylabel="hourglass / internal energy (%)"); ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
    aw, af = val(R, "ALLAE/IE WALL end of hold"), val(R, "ALLAE/IE_peak DFRAME end of hold")
    gw = val(R, "ALLAE growth after the crimp WALL")
    title(ax, "Hourglass (artificial) energy", f"end of hold: wall {aw:.1f} %" + (f" (+{gw:.1f} % after the crimp)" if gw is not None else "") + (f", frame {af:.1f} % of peak IE" if af is not None else ""))

    # (D) clinical sizing for plausibility 
    ax=fig.add_subplot(gs[0,3]); style(ax)
    if "sizing" in G:
        sz,cl=G["sizing"], cfg.CLINICAL; names=["oversizing\nplanned (02b)", "oversizing\nvs band pre", "oversizing\nvs deformed", "expansion\nperimeter", "expansion\narea"]
        v = [sz["planned"], sz["over_pre"]["perimeter_derived_pct"], sz["over_post"]["perimeter_derived_pct"], sz["stretch"], sz["area"]]
        ax.fill_between([-0.45, 1.45], *cl["oversizing_range_pct"], color=GRID, lw=0, zorder=0); ax.hlines(cl["oversizing_mean_pct"], -0.45, 1.45, color=INK2, lw=1.2, ls="--", zorder=1)
        ax.bar(range(5), v, width=0.6, color=[MUTED, BLUE, BLUE, ORANGE, ORANGE]); ax.axhline(0, color=BASE, lw=0.8)
        for x, y in enumerate(v):
            ax.text(x, y + (0.6 if y >= 0 else -0.6), f"{y:+.1f}", ha="center", va="bottom" if y >= 0 else "top", color=INK2, fontsize=8.5)
        ax.set_xticks(range(5)); ax.set_xticklabels(names, fontsize=7.8); ax.set_ylabel("%"); ax.set_ylim(min(0, min(v)) - 3, max(v) * 1.3)
        title(ax, "Clinical sizing (plausibility only)", f"grey = clinical oversizing {cl['oversizing_range_pct'][0]:g}-{cl['oversizing_range_pct'][1]:g} %, dashed = mean {cl['oversizing_mean_pct']:g} % (Penta 2025)")

    # (E) seal line
    ax=fig.add_subplot(gs[1,0]); style(ax)
    if "seal_gap" in G:
        sg=np.array(G["seal_gap"],float); ang=(np.arange(len(sg)) + 0.5) * 360/len(sg)
        ax.fill_between(ang, 0.3, np.maximum(sg, 0.3), color=RED, alpha=0.15, lw=0, step="mid"); ax.plot(ang, sg, color=BLUE, lw=1.8, drawstyle="steps-mid")
        ax.axhline(0.3, color=INK2, lw=1, ls="--"); ax.text(358, 0.32, "0.3 mm", color=INK2, fontsize=8.5, ha="right", va="bottom")
        for d_ in dev["anchor_angles_deg"]:
            ax.axvline(d_, color=AQUA, lw=0.8, ls=":", zorder=0)
        ax.set(xlim=(0, 360), ylim=(0, max(0.5, np.nanmax(sg) * 1.2)), xlabel="angle about the cuff axis (deg)   (dotted = anchors)", ylabel="closest gap device - tissue (mm)")
        ax.set_xticks(range(0, 361, 90)); nab = int(np.nansum(sg > 0.3))
        title(ax, "Closed seal line (PVL criterion)" if nab == 0 else "Seal line OPEN (PVL criterion)", f"{G.get('seal_dev', 'device')} vs deformed wall: worst angle {np.nanmax(sg):.2f} mm, {nab} of {len(sg)} angles above 0.3 mm (red)")

    # (F) contact band + deformed annulus + anchor landing
    ax=fig.add_subplot(gs[1,1]); style(ax)
    if "band_lo" in G:
        lo,hi=np.array(G["band_lo"],float),np.array(G["band_hi"],float); ang=(np.arange(len(lo)) + 0.5) * 360/len(lo)
        ax.fill_between(ang, lo, hi, color=BLUE, alpha=0.35, lw=0, step="mid", label="device-tissue contact (gap <= 0.3 mm)")
        rt = np.degrees(G["ring_z_theta"]); ax.plot(rt, G["ring_z0"], color=MUTED, lw=1.2, ls="--", label="annulus before"); ax.plot(rt, G["ring_z1"], color=INK2, lw=1.6, label="annulus after")
        if "anchor_clear_end" in G:
            za = np.interp(np.radians(G["anchor_deg"]), G["ring_z_theta"], G["ring_z1"], period=2 * np.pi) + np.array(G["anchor_clear_end"])
            ax.plot(G["anchor_deg"], za, "v", color=AQUA, ms=8, label="anchor, most atrial point")
            for d_, z_, c_ in zip(G["anchor_deg"], za, G["anchor_clear_end"]):
                ax.text(d_ + 6, z_, f"{c_:.1f}", ha="left", va="center", fontsize=7.5, color=INK2)
            ax.set_ylim(max(np.nanmax(hi), za.max()) + 1.2, min(np.nanmin(lo), np.min(G["ring_z1"])) - 0.8)
        ax.set(xlim=(0, 360), xlabel="angle about the cuff axis (deg)", ylabel="axial height, + toward the ventricle (mm)"); ax.set_xticks(range(0, 361, 90))
        if "anchor_clear_end" not in G:
            ax.invert_yaxis()
        ax.legend(frameon=False, fontsize=7.2, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
        lc = row(R, "landing"); band = row(R, "contact band")
        title(ax, "Landing: anchors ventricular of the deformed annulus", (f"min clearance {lc['value']:.2f} mm ({lc['verdict']}); " if lc else "") + (f"contact {band['value'].split('|')[0].strip()} mm" if band else ""))

    # (G) device and wall force plus penetration over time
    ax=fig.add_subplot(gs[1,2]); style(ax); phases(ax,W)
    t=Z["times"]
    if "cnormf" in Z.files:
        Fr,Fz,Fl,Fa=chk.wall_force(Z,o,ez)
        ax.plot(t, Fr, "-o", ms=2.5, color=BLUE, lw=1.5, label="radial force on the wall (N)"); ax.plot(t, Fl, color=MUTED, lw=1, label="net lateral force (N)")
        ax.axvspan(t[-1] - chk.WINDOW_SETTLE*float(info["time"].get("time_scale",1.0)), t[-1], fc="none", ec=INK2, hatch="///", lw=0, alpha=0.35)
    ax.set(xlabel="total time (s)", ylabel="force (N)")
    ax2 = ax.twinx(); pen = np.maximum(0, -Z["copen"].min(1)) if "copen" in Z.files else np.zeros_like(t)
    ax2.plot(t, pen, color=RED, lw=1.8, label="max penetration (mm)"); ax2.axhline(0.3, color=RED, lw=0.9, ls="--"); ax2.text(t[-1], 0.31, "gate 0.3 mm ", color=RED, fontsize=7.5, va="bottom", ha="right")
    ax2.set_ylim(0, max(0.4, pen.max() * 1.3)); ax2.set_ylabel("penetration (mm)", color=RED); ax2.tick_params(colors=RED, labelsize=8); ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
    fr_, st_, pe_ = val(R, "radial force on the wall, end"), val(R, "settling: radial force"), val(R, "max penetration, end")
    title(ax, "Device -> wall force and penetration", (f"end of hold {fr_:.2f} N (settling {st_:.1f} %); " if fr_ is not None else "") + f"penetration {pe_:.3f} mm (gate 0.3)")

    # (H) key numbers 
    ax=fig.add_subplot(gs[1,3]); ax.axis("off")
    K = [("Radial / hoop force on the wall", "radial force on the wall, end", "hoop force", "{:.2f} N / {:.2f} N"),
         ("Frame under-expansion / self-centring", "under-expansion", "self-centring", "{:.1f} % / {:.2f} mm"),
         ("Wall |U| p99 / max", "wall displacement", None, None),
         ("Wall contact area / pressure p99", "wall contact area", "wall contact pressure", "{:.0f} mm2 / {:.0f} kPa"),
         ("Crimp force peak (RRF) / frame LE p99 at crimp", "crimp force", "frame LE max principal at crimp end", None),
         ("Anchor bending strain max (end | peak)", "anchor bending strain", None, None),
         ("Model: nodes (cap 250k) / DoF", "model nodes", "Abaqus variables", "{:,.0f} / {:,.0f}")]
    y=0.98
    for lab_, k1, k2, f in K:
        if row(R,k1) is None:
            continue
        if k1=="wall displacement":
            v = f"{val(R, k1, 1):.2f} / {val(R, k1, 2):.2f} mm"
        elif k1=="crimp force":
            v = f"{val(R, k1):.0f} N / {val(R, k2, 1):.2f} %"
        elif k1=="anchor bending strain":
            v=row(R,k1)["value"] + " %"
        elif k2=="wall contact pressure":
            v = f.format(val(R, k1), val(R, k2, 0))
        else:
            v = f.format(val(R, k1), val(R, k2)) if val(R, k2) is not None else f"{val(R, k1):.3g}"
        ax.text(0.0, y, lab_, color=INK2, fontsize=9, transform=ax.transAxes, va="top"); ax.text(0.0, y - 0.055, v, color=INK, fontsize=12.5, fontweight="bold", transform=ax.transAxes, va="top")
        y -= 0.142
    ax.text(0.0, y, f"FEA {info.get('fea_repo', '?')}, shape {info.get('shape_repo', '?')}  |  full table + time histories: post/{name}_report.pdf (21f)", color=MUTED, fontsize=7.5, transform=ax.transAxes, va="top")
    post = dep / "post"; post.mkdir(exist_ok=True); out = post / f"{name}_summary.png"
    fig.savefig(out, dpi=140, facecolor=SURFACE, bbox_inches="tight"); plt.close(fig); print("wrote", out)

if __name__=="__main__":
    main()

