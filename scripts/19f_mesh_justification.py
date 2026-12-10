"""
19f_mesh_justification.py -- ONE intuitive figure + json that justifies the frozen strut mesh of the device (no full grid study).

Usage: python 19f_mesh_justification.py --device evoque_44_ct --meshes frame_hex_h185nl3 frame_hex_h160nl2 frame_hex_h145nl3 --chosen frame_hex_h185nl3
Reads : runs/_device/<device>/air_<mesh>/<device>_<mesh>_air_results.npz + _info.json  (03c --air, 05f), 18f_air_study.study()
Writes: runs/_device/<device>/mesh_study/mesh_justification.png + .json

Idea: the raw plate force of an explicit air crimp contains three parts. Plate work = frame internal energy (the real, rate-free resistance)
+ viscous dissipation (mass-proportional damping alpha * M * v) + kinetic energy. Variable mass scaling to a COMMON dt_frame adds MORE mass to a
FINER mesh (smaller elements -> smaller stable increment), so the damping + inertia parts grow with refinement although the material response
does not. Rate-free mean radial force over a diameter window = 2 * d(ALLIE_frame) / |dD| (the 12 plates move dD/2 each); on release the frame
gives back 2 * (-dALLIE) / dD. In-heart QoIs are read at the END of the hold after settling (v -> 0), where only the rate-free part acts.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import fea_config as cfg

spec = importlib.util.spec_from_file_location("air", Path(__file__).with_name("18f_air_study.py")); air = importlib.util.module_from_spec(spec); spec.loader.exec_module(air)

TOL, NODE_CAP = 0.05, 250_000
INK, MUTED, GRID, BAND = "#0b0b0b", "#898781", "#e1e0d9", "#f2f1ec"
COL = ["#2a78d6", "#eb6834", "#1baf7a"]                      # categorical slots 1-3 (fixed order = mesh order)
CRIMP_W = ((0.90, 0.75),)                                       # D/D0 window on the loading branch, BEFORE the strut-strut contact spikes (< 0.72 D0)
REL_W = ((0.62, 0.75), (0.75, 0.85), (0.85, 0.95))              # D/D0 windows on the release branch

def energy_forces(dev,mesh):
    """rate free raw and mean radial force per D/D0 window from the energy histories (300 points, smooth) """
    d=cfg.RUNS/"_device" / dev / f"air_{mesh}"; Z = np.load(d / f"{dev}_{mesh}_air_results.npz"); lab = Z["labels"]
    t=Z["hist_DFRAME_ALLIE"][:,0];F,D=0.0,[]
    for n in Z["plate_rp"]:
        x0 = Z["X0"][np.searchsorted(lab, n)]; e0 = np.array([x0[0], x0[1], 0.0]); r0 = np.linalg.norm(e0); e0 /= r0
        g = lambda q: np.interp(t, Z[f"hist_n{int(n)}_{q}"][:, 0], Z[f"hist_n{int(n)}_{q}"][:, 1])
        F = F + (-np.stack([g(f"RF{i}") for i in (1, 2, 3)], 1) @ e0); D.append(2 * (r0 + np.stack([g(f"U{i}") for i in (1, 2, 3)], 1) @ e0))
    D=np.mean(D,0); D0=D[0]; W=np.concatenate([[0],np.cumsum(0.5*(F[1:]+F[:-1])*(-np.diff(D))/2)])  # plate work on the frame
    IE,VD,KE=Z["hist_DFRAME_ALLIE"][:, 1], Z["hist_ASM_ALLVD"][:, 1], Z["hist_ASM_ALLKE"][:, 1]
    info=json.loads((d / f"{dev}_{mesh}_air_info.json").read_text()); ph = info["time"]["phases"]; tc, t2 = ph["crimp"][1], ph["release"][1]
    out=dict(crimp={},release={})
    for lo,hi in CRIMP_W:
        cr = t <= tc + 1e-9; i0 = np.flatnonzero(cr & (D <= lo * D0))[0]; i1 = np.flatnonzero(cr & (D <= hi * D0))[0]; dD = D[i0] - D[i1]
        out["crimp"][f"{lo:.2f}-{hi:.2f}"] = dict(rate_free=2 * (IE[i1] - IE[i0]) / dD, plate=2 * (W[i1] - W[i0]) / dD,
                                                  damping=2 * (VD[i1] - VD[i0]) / dD, kinetic=2 * (KE[i1] - KE[i0]) / dD)
    for lo, hi in REL_W:
        rel = (t >= tc) & (t <= t2); i0 = np.flatnonzero(rel & (D >= lo * D0))[0]; i1 = np.flatnonzero(rel & (D >= hi * D0))[0]; dD = D[i1] - D[i0]
        out["release"][f"{lo:.2f}-{hi:.2f}"] = dict(rate_free=2 * (IE[i0] - IE[i1]) / dD, plate=2 * (W[i0] - W[i1]) / dD, damping=2 * (VD[i1] - VD[i0]) / dD)
    # added mass of the variable mass scaling (frame) at the end of the crimp
    C = np.searchsorted(lab, Z["frame_conn"]); X = Z["X0"]; V = 0
    for a, b, c, e in [(0, 1, 3, 4), (1, 2, 3, 6), (1, 4, 5, 6), (3, 4, 6, 7), (1, 3, 4, 6)]:
        V = V + np.abs(np.einsum("ij,ij->i", np.cross(X[C[:, b]] - X[C[:, a]], X[C[:, c]] - X[C[:, a]]), X[C[:, e]] - X[C[:, a]])) / 6
    srt = np.argsort(Z["frame_el"]); order = srt[np.searchsorted(Z["frame_el"][srt], Z["frame_field_el"])]
    k = int(np.argmin(np.abs(Z["dev_times"] - tc))); out["mass_factor"] = float((V[order] * Z["frame_EMSF"][k]).sum() / V.sum())
    out["ALLVD_end"], out["ALLIE_max"] = float(VD[-1]), float(IE.max())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="evoque_44_ct")
    ap.add_argument("--meshes", nargs="+", default=["frame_hex_h185nl3", "frame_hex_h160nl2", "frame_hex_h145nl3"], help="coarse ... finest (last = reference)")
    ap.add_argument("--chosen", default="frame_hex_h185nl3"); ap.add_argument("--heart_nodes", type=int, default=230_040, help="in-heart model nodes with the chosen mesh (03c log)")
    a = ap.parse_args(); dev = a.device
    Q = [air.study(dev, m) for m in a.meshes]; E = [energy_forces(dev, m) for m in a.meshes]; ref = len(a.meshes) - 1
    ich = a.meshes.index(a.chosen); heart = [a.heart_nodes - Q[ich]["nodes"] + q["nodes"] for q in Q]     # in-heart = wall/anchors/skin + frame
    rel = lambda v, r: (v - r) / abs(r)
    # rows of the difference plot: (label, values per mesh, kind)  kind: decision (rate-free / strain) or raw (rate-contaminated, information)
    rows = []
    for w in CRIMP_W:
        k = f"{w[0]:.2f}-{w[1]:.2f}"; rows.append((f"crimp force, rate-free, {k} D0", [e["crimp"][k]["rate_free"] for e in E], "decision"))
    for w in REL_W:
        k = f"{w[0]:.2f}-{w[1]:.2f}"; rows.append((f"release force, rate-free, {k} D0", [e["release"][k]["rate_free"] for e in E], "decision"))
    rows += [("strain LE p99 at crimp end", [q["LE_p99_crimp"] for q in Q], "decision"), ("transformed share at crimp end", [q["transformed"] for q in Q], "decision"),
             ("crimp force at the plates (raw), 0.90-0.75 D0", [e["crimp"]["0.90-0.75"]["plate"] for e in E], "raw"),
             ("release force at the plates (raw), 0.62-0.75 D0", [e["release"]["0.62-0.75"]["plate"] for e in E], "raw"),
             ("lift-off diameter (raw)", [q["D_liftoff"] for q in Q], "raw")]
    worst = max(abs(rel(v[ich], v[ref])) for _, v, kd in rows if kd == "decision")
    ok_cap = heart[ich] < NODE_CAP
    verdict = (f"FREEZE {a.chosen}: rate-free device QoIs within {100 * worst:.1f} % of the finest mesh ({a.meshes[ref]}), "
               f"in-heart model {heart[ich]:,} nodes < {NODE_CAP:,} cap. Device-mesh uncertainty U_device = {100 * worst:.0f} % on the device radial force.")
    if worst >= 2 * TOL or not ok_cap:
        verdict = f"DO NOT FREEZE {a.chosen}: worst rate-free difference {100 * worst:.1f} % / in-heart nodes {heart[ich]:,}"

    fig = plt.figure(figsize=(17, 11.5), facecolor="white"); g = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.38, wspace=0.28)
    # (a) cross-section sketches
    ax = fig.add_subplot(g[0, 0]); ax.set_aspect("equal"); ax.axis("off")
    for i, (m, q) in enumerate(zip(a.meshes, Q)):
        Wd, T = q["across_W"] * q["h"], json.loads((cfg.RUNS / "_device" / dev / f"air_{m}" / f"{dev}_{m}_air_info.json").read_text())["forcebc"]["mesh_qc"]["T_outer"]
        x0 = i * 0.75; ax.add_patch(plt.Rectangle((x0, 0), Wd, T, fc=BAND, ec=COL[i], lw=2))
        for j in range(1, int(np.ceil(q["across_W"]))):
            ax.plot([x0 + j * q["h"]] * 2, [0, T], color=COL[i], lw=0.8)
        for j in range(1, q["NL"]):
            ax.plot([x0, x0 + Wd], [j * T / q["NL"]] * 2, color=COL[i], lw=0.8)
        ax.text(x0 + Wd / 2, -0.07, f"h {q['h']} mm\n{q['across_W']:.2f} across W\n{q['NL']} layers", ha="center", va="top", fontsize=8.5, color=INK)
        ax.text(x0 + Wd / 2, T + 0.04, m.replace("frame_hex_", ""), ha="center", fontsize=9, color=INK, weight="bold" if m == a.chosen else "normal")
    ax.annotate("", xy=(0, -0.42), xytext=(Q[0]["across_W"] * Q[0]["h"], -0.42), arrowprops=dict(arrowstyle="<->", color=MUTED))
    ax.text(Q[0]["across_W"] * Q[0]["h"] / 2, -0.47, "W (circumferential, in-plane bending\n= crimp + radial force)", ha="center", va="top", fontsize=8, color=MUTED)
    ax.annotate("", xy=(-0.05, 0), xytext=(-0.05, 0.435), arrowprops=dict(arrowstyle="<->", color=MUTED)); ax.text(-0.08, 0.22, "T (radial)", rotation=90, ha="right", va="center", fontsize=8, color=MUTED)
    ax.set_xlim(-0.2, 2.1); ax.set_ylim(-0.75, 0.6); ax.set_title("(a) strut cross-section, outer frame (C3D8R hexes)", loc="left", fontsize=10)
    # (b) raw force-diameter curves
    ax = fig.add_subplot(g[0, 1])
    for i, q in enumerate(Q):
        t, F, D = q["curve"]; ax.plot(D, F, color=COL[i], lw=1.5, label=a.meshes[i].replace("frame_hex_", ""))
    ax.set_xlabel("plate diameter (mm)"); ax.set_ylabel("total radial force on the 12 plates (N)"); ax.grid(color=GRID, lw=0.6); ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("(b) raw plate force: crimp (upper) + release (lower) branch\nincludes damping + inertia of the mass-scaled frame", loc="left", fontsize=10)
    # (c) work decomposition in the crimp window
    ax = fig.add_subplot(g[0, 2]); k = "0.90-0.75"; x = np.arange(len(a.meshes))
    parts = [("rate_free", "frame internal energy (rate-free)", "#2a78d6"), ("damping", "mass-proportional damping", "#898781"), ("kinetic", "kinetic energy", "#c3c2b7")]
    bot = np.zeros(len(x))
    for key, lab_, c in parts:
        v = np.array([e["crimp"][k][key] for e in E]); ax.bar(x, v, 0.55, bottom=bot, color=c, edgecolor="white", lw=2, label=lab_); bot += v
    for i, e in enumerate(E):
        ax.text(i, bot[i] + 2, f"{e['crimp'][k]['plate']:.0f} N at plates\nmass x{e['mass_factor']:,.0f}", ha="center", fontsize=8, color=INK)
        ax.text(i, e["crimp"][k]["rate_free"] / 2, f"{e['crimp'][k]['rate_free']:.1f}", ha="center", va="center", fontsize=9, color="white", weight="bold")
    ax.set_xticks(x, [m.replace("frame_hex_", "") for m in a.meshes]); ax.set_ylabel("mean radial force over 0.90-0.75 D0 (N)"); ax.set_ylim(0, bot.max() * 1.25)
    ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_title("(c) where the plate work goes (crimp): damping + inertia grow with\nthe added mass; the rate-free (blue) part is the decision QoI", loc="left", fontsize=10)
    # (d) difference vs the finest mesh
    ax = fig.add_subplot(g[1, 0:2]); y = np.arange(len(rows))[::-1]
    ax.axvspan(-100 * TOL, 100 * TOL, color=BAND, zorder=0); ax.axvline(0, color=MUTED, lw=0.8)
    for i in range(len(a.meshes) - 1):
        for yy, (lab_, v, kd) in zip(y, rows):
            d_ = 100 * rel(v[i], v[ref]); ax.plot(d_, yy + (0.12 if i else -0.12), "o", ms=8, mfc=COL[i] if kd == "decision" else "white", mec=COL[i], mew=1.8)
    ax.set_yticks(y, [f"{lab_}" + ("" if kd == "decision" else "  [info]") for lab_, v, kd in rows], fontsize=8.5)
    ax.set_xlabel(f"difference vs the finest mesh {a.meshes[ref].replace('frame_hex_', '')} (%)   (shaded = +-{100 * TOL:.0f} %)")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_xlim(-20, 32)
    for i in range(len(a.meshes) - 1):
        ax.plot([], [], "o", mfc=COL[i], mec=COL[i], label=f"{a.meshes[i].replace('frame_hex_', '')} (filled = decision QoI, open = raw/info)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("(d) mesh effect on the device QoIs (filled = decision: rate-free forces + strains; open = raw plate forces, rate-contaminated)", loc="left", fontsize=10)
    # (e) table + decision
    ax = fig.add_subplot(g[1, 2]); ax.axis("off")
    cells = [["hex / frame nodes"] + [f"{q['hex']:,} / {q['nodes']:,}" for q in Q],
             ["in-heart model nodes"] + [f"{n:,} " + ("OK" if n < NODE_CAP else "> cap") for n in heart],
             ["added mass (x)"] + [f"{e['mass_factor']:,.0f}" for e in E],
             ["hourglass AE/IE crimp end"] + [f"{100 * q['AE_IE_crimp_end']:.1f} %" for q in Q],
             ["KE/IE hold end"] + [f"{100 * q['KE_IE_hold_end']:.2f} %" for q in Q],
             ["LE p99 after release"] + [f"{100 * q['LE_p99_end']:.2f} %" for q in Q]]
    T_ = ax.table(cellText=cells, colLabels=[""] + [m.replace("frame_hex_", "") for m in a.meshes], loc="upper center", cellLoc="center", colLoc="center")
    T_.auto_set_font_size(False); T_.set_fontsize(8.5); T_.scale(1, 1.6); T_.auto_set_column_width(list(range(len(a.meshes) + 1)))
    for (r_, c_), cell in T_.get_celld().items():
        cell.set_edgecolor(GRID)
        if c_ == ich + 1: cell.set_facecolor("#eaf2fc")
    ax.text(0.0, 0.30, "decision", fontsize=10, weight="bold", transform=ax.transAxes)
    ax.text(0.0, 0.27, verdict + f"\n\nWhy not finer: {a.meshes[ref].replace('frame_hex_', '')} needs {heart[ref]:,} in-heart nodes "
            f"({'over' if heart[ref] >= NODE_CAP else 'under'} the {NODE_CAP:,} licence cap). In-heart QoIs are read after settling (v -> 0), where damping + inertia vanish: "
            "only the rate-free response acts. Settling gate checked per run (07f).", fontsize=8.5, va="top", wrap=True, transform=ax.transAxes)
    ax.set_title("(e) budget, numerical checks, decision", loc="left", fontsize=10)
    tph = json.loads((cfg.RUNS / "_device" / dev / f"air_{a.chosen}" / f"{dev}_{a.chosen}_air_info.json").read_text())["time"]["phases"]   # times of the runs read
    fig.suptitle(f"{dev}: strut-mesh justification in air (frame only, lam {cfg.CRIMP_LAMBDA_MAX}, crimp {tph['crimp'][1] - tph['crimp'][0]:g} s, release {tph['release'][1] - tph['release'][0]:g} s, "
                 f"same dt_frame for all meshes)", fontsize=12.5, x=0.02, ha="left")
    out = cfg.RUNS / "_device" / dev / "mesh_study"; out.mkdir(exist_ok=True)
    fig.savefig(out / "mesh_justification.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    js = dict(device=dev, meshes=a.meshes, chosen=a.chosen, reference=a.meshes[ref], tolerance=TOL, worst_rate_free_diff=worst, in_heart_nodes=dict(zip(a.meshes, heart)),
              verdict=verdict, rows=[dict(qoi=l_, kind=kd, values=dict(zip(a.meshes, map(float, v))), diff_vs_ref=dict(zip(a.meshes, [float(rel(x_, v[ref])) for x_ in v])))
                                     for l_, v, kd in rows], energy=dict(zip(a.meshes, E)))
    (out / "mesh_justification.json").write_text(json.dumps(js, indent=1, default=float))
    for l_, v, kd in rows:
        print(f"{l_:<50} " + "  ".join(f"{x_:8.2f}" for x_ in v) + "   " + "  ".join(f"{100 * rel(x_, v[ref]):+6.1f}%" for x_ in v[:-1]) + ("" if kd == "decision" else "  [info]"))
    print(verdict); print("wrote", out / "mesh_justification.png")

if __name__ == "__main__":
    main()