"""
ONE self-explanatory summary PNG per run (stage-0 prescribed BC, force BC, sensitivity or UQ run): identity of the run,
credibility checks with gate + PASS/FLAG, QoIs at the end of the hold, superelastic sanity checks, and the time histories behind them.

Usage: python 16f_run_summary.py --id SYN_0001 --level L3 --tag cen_hard_ramp0.2_fbc_ct [--npz path]
Reads : deploy_<level>_<tag>/<name>_results.npz + _info.json, post/<name>_checks.json (07f: run it first)
Writes: deploy_<level>_<tag>/post/<name>_summary.png

every QoI is read at the END OF THE HOLD, after the frame and wall have settled. Crimp + release are transient
by design (fast ramps, mass-scaled frame), so their kinetic-energy ratios are reported, not gated; the gates that matter are at the end of the hold.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import textwrap
import numpy as np
import fea_config as cfg

spec = importlib.util.spec_from_file_location("chk", Path(__file__).with_name("07f_che" \
"cks_fbc.py")); chk = importlib.util.module_from_spec(spec); spec.loader.exec_module(chk)

INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
PART_COL = dict(WALL="#2a78d6", DFRAME="#eb6834", ANC_B="#1baf7a", ASM="#898781")             # fixed colour per part (categorical slots 1-3 + neutral)
PHASE_COL = dict(crimp="#f2f1ec", ramp="#f2f1ec", release="#f7f6f2", hold="#eaf2fc")
VERDICT = dict(PASS=("PASS", "#e3f1e3"), FLAG=("! FLAG", "#fde9d9"), INFO=("info", "white"))

def fmt(v):
    if v is None:
        return "n/a"
    if isinstance(v,str):
        return v
    return f"{v:.3g}" if abs(v) < 1e4 else f"{v:,.0f}"

def table(ax,rows,title,width=64,cw=(0.53, 0.17, 0.10, 0.10, 0.10)):
    """rows of 07f -> table: check | value | unit | gate | verdict (verdict cell tinted + labelled, never colour alone)"""
    ax.axis("off"); ax.set_title(title,loc="left",fontsize=10,color=INK)
    if not rows:
        return
    cells=[[textwrap.shorten(r["check"], width), fmt(r["value"]), r["unit"], r["gate"], VERDICT[r["verdict"]][0]] for r in rows]
    T=ax.table(cellTExt=cells,colLabels=["check / quantity", "value", "unit", "gate", "verdict"], loc="upper left", cellLoc="left", colLoc="left",
                 colWidths=list(cw))
    T.auto_set_font_size(False); T.set_fontsize(7.6);T.scale(1,1.12)
    for (i, j), c in T.get_celld().items():
        c.set_edgecolor(GRID); c.set_linewidth(0.6)
        if i == 0:
            c.set_text_props(weight="bold", color=INK); c.set_facecolor("#f2f1ec")
        elif j == 4:
            c.set_facecolor(VERDICT[rows[i - 1]["verdict"]][1])

def phases(ax,W):
    for ph,(a,b) in W.items():
        ax.axvspan(a,b,color=PHASE_COL.get(ph,"white"),zorder=0)
        ax.text((a + b) / 2, 1.0, ph, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.5, color=MUTED)

def main():
    ap=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id",default="SYN_0001");ap.add_argument("--level",default="L3");ap.add_argument("--tag",required=True); ap.add_argument("--npz",default="")
    a=ap.parse_args(); run=cfg.RUNS/a.id;name=f"{a.id}_{a.level}_{a.tag}"; dep = run / f"deploy_{a.level}_{a.tag}"
    Z=np.load(a.npz or dep / f"{name}_results.npz"); info = json.loads((dep / f"{name}_info.json").read_text())
    C = json.loads((dep / "post" / f"{name}_checks.json").read_text()); rows, W = C["rows"], {k: tuple(v) for k, v in C["windows"].items()}
    fb = info.get("forcebc", {}); mat = info.get("material", {}); sup = info.get("support", {})
    bc = "FORCE BC: plate crimp + superelastic self-expansion" if fb else "STAGE-0 BC: envelope driven to the nominal shape (prescribed)"
    ident = (f"{bc}  |  wall L3 C3D10M, {mat.get('name', '?')} ({mat.get('model', '?')}), supports k x{sup.get('k_scale', 1.0):g}, "
             f"frame-wall friction {fb.get('mu_wall', info.get('friction', 0.0)):g}, contact hard, penalty x{info.get('penalty_scale', 1.0):g}")
    if fb:
        ident += (f"\ndevice {fb['device']} ({fb['mesh']}: h {fb['mesh_qc']['h']} mm, {fb['mesh_qc']['elements_across_width']:.2f} across W, {fb['mesh_qc']['NL']} layers), "
                  f"crimp ratio {fb['lam']:.2f}, skirt {'ON' if fb.get('skirt') else 'OFF'}, room skin {fb['room_mm']} mm, dt_frame {fb['dt_frame']:g} s, alpha {fb['alpha_frame']:g}/s")
    ident += "\nphases: " + ", ".join(f"{k} {v[0]:.3g}-{v[1]:.3g} s" for k, v in W.items()) + "   |   QoIs are read at the END OF THE HOLD (frame + wall at rest)"
    flags = [r["check"] for r in rows if r["verdict"] == "FLAG"]
    verdict = "ALL GATES PASS" if not flags else f"{len(flags)} FLAG(S): " + "; ".join(flags)

    nq = len([r for r in rows if r["group"] in ("quasi-static", "mesh")])
    hh = [1.5, 0.27 * nq + 0.8, 4.4]; fig = plt.figure(figsize=(19, sum(hh)), facecolor="white")
    g = fig.add_gridspec(3, 1, height_ratios=hh, hspace=0.08)
    gt = g[1].subgridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.06); gp = g[2].subgridspec(1, 3, wspace=0.22)
    ax = fig.add_subplot(g[0]); ax.axis("off")
    ax.text(0, 1, name, fontsize=14, weight="bold", va="top", color=INK)
    ax.text(0, 0.80, ident, fontsize=9, va="top", color=INK, linespacing=1.5)
    ax.text(0, -0.02, ("PASS  " if not flags else "! ") + "\n".join(textwrap.wrap(verdict, 210)), fontsize=9.5, va="bottom", ha="left", color=INK,
            bbox=dict(boxstyle="round,pad=0.4", fc="#e3f1e3" if not flags else "#fde9d9", ec=GRID))
    qs = [r for r in rows if r["group"] in ("quasi-static", "mesh")]
    qoi = [r for r in rows if r["group"] == "QoI"] + [r for r in rows if r["group"] == "superelastic"]
    table(fig.add_subplot(gt[0]), qs, "credibility checks (quasi-static explicit, energy, penetration, settling, mesh)")
    table(fig.add_subplot(gt[1]), qoi, "QoIs at the end of the hold + superelastic sanity", width=56, cw=(0.47, 0.23, 0.10, 0.10, 0.10))
    # (1) KE/IE per part
    ax = fig.add_subplot(gp[0]); phases(ax, W)
    for part, c in PART_COL.items():
        ke, ie = chk.hist(Z, f"hist_{part}_ALLKE"), chk.hist(Z, f"hist_{part}_ALLIE")
        if ke is None or ie is None:
            continue
        m = ie[:, 1] > 0.05 * ie[:, 1].max(); r = np.interp(ie[:, 0], ke[:, 0], ke[:, 1]) / np.maximum(ie[:, 1], 1e-12)
        ax.semilogy(ie[m, 0], 100 * r[m], color=c, lw=1.4, label=part)
    ax.axhline(5, color=INK, lw=0.8, ls="--"); ax.text(ax.get_xlim()[0], 5, " 5 % gate", fontsize=7.5, va="bottom", color=INK)
    ax.set_xlabel("total time (s)"); ax.set_ylabel("KE / IE (%)"); ax.grid(color=GRID, lw=0.5); ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_title("kinetic / internal energy per part (gated at hold)", loc="left", fontsize=10, pad=14)
    # (2) ALLAE/IE per part
    ax = fig.add_subplot(gp[1]); phases(ax, W)
    for part, c in PART_COL.items():
        ae, ie = chk.hist(Z, f"hist_{part}_ALLAE"), chk.hist(Z, f"hist_{part}_ALLIE")
        if ae is None or ie is None:
            continue
        m = ie[:, 1] > 0.05 * ie[:, 1].max(); r = np.interp(ie[:, 0], ae[:, 0], ae[:, 1]) / np.maximum(ie[:, 1], 1e-12)
        ax.plot(ie[m, 0], 100 * r[m], color=c, lw=1.4, label=part)
    for gte, lab_ in ((5, "wall 5 %"), (10, "frame 10 %")):
        ax.axhline(gte, color=INK, lw=0.8, ls="--"); ax.text(ax.get_xlim()[0], gte, " " + lab_, fontsize=7.5, va="bottom", color=INK)
    ax.set_xlabel("total time (s)"); ax.set_ylabel("ALLAE / IE (%)"); ax.grid(color=GRID, lw=0.5); ax.legend(frameon=False, fontsize=8)
    ax.set_title("hourglass (artificial) / internal energy per part", loc="left", fontsize=10, pad=14)
    # (3) radial force on the wall + settling window
    ax = fig.add_subplot(gp[2]); phases(ax, W)
    if "cnormf" in Z.files:
        dname = C.get("device_full") or info.get("forcebc", {}).get("device_full")
        T_ = np.array(json.loads((run / dname / "device_full.json").read_text())["device_to_world"]); o, ez = T_[:3, 3], T_[:3, :3] @ np.array([0.0, 0.0, 1.0])
        Fr, Fz, Fl, Fa = chk.wall_force(Z, o, ez); t = Z["times"]
        ax.plot(t, Fr, "-o", ms=3, color=PART_COL["WALL"], lw=1.4, label="radial force on the wall")
        ax.plot(t, Fl, "-", color=MUTED, lw=1.0, label="net lateral force")
        ax.axvspan(t[-1] - chk.WINDOW_SETTLE, t[-1], fc="none", ec=INK, hatch="///", lw=0, alpha=0.35)
        ax.annotate(f"end of hold: {Fr[-1]:.2f} N", (t[-1], Fr[-1]), xytext=(-8, -16), textcoords="offset points", ha="right", fontsize=8.5, color=INK)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_xlabel("total time (s)"); ax.set_ylabel("force (N)"); ax.grid(color=GRID, lw=0.5)
    ax.set_title("device -> wall force (hatched = settling window)", loc="left", fontsize=10, pad=14)
    post = dep / "post"; post.mkdir(exist_ok=True); out = post / f"{name}_summary.png"
    fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig); print("wrote", out)

if __name__=="__main__":
    main()

    