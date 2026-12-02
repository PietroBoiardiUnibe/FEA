"""
The strut-mesh ADEQUACY figure replacing a grid convergence-independence study for the whole device; 3 in-air (not in the heart model)
trials of crimping were performed,  the device QoIs that drive the wall deformation, a +-5 % gate around the finest affordable mesh,
and close-up renderings of the meshes.

Usage: python 20f_mesh_adequacy.py --device evoque_44_ct --meshes frame_hex_h185nl3 frame_hex_h160nl2 frame_hex_h145nl3 --chosen frame_hex_h185nl3
Reads : runs/_device/<device>/air_<mesh>/ (03c --air + 05f), cfg.DEVICES/<device>/<mesh>.vtu (02d), 18f study(), 19f energy_forces()
Writes: runs/_device/<device>/mesh_study/mesh_adequacy.png + .csv

Decision QoIs (gate: chosen ,esh within +- 5% of the finest): rate-free crimp force (RRF 0.90-0.75 D0), rate-free release force (COF,
0.85-0.95 D0 = the diameters the frame reaches in the heart), crimp-end strain LE p99 (maxima are mesh sensitive and may spike), transformed martensite (share), crimp
end Von Mises stress p99 to see where yield points and fatigue spots could be localized (although not linear eleatsic ductile material, nitinol has
no plasticity for 6-8% strains that can be fully recovered)
Numerical checks (absolute gates): recovery after release (LE p99 < 1 %), hourglass ALLAE/IE at crimp end (< 10 %), KE/IE at the end of
the hold (< 1 %: the state that is read is at rest).
"""
import argparse
import csv
import importlib.util
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import fea_config as cfg

def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

air,m19=load("18f_air_study"), load("19f_mesh_justification")
pv.OFF_SCREEN = True
TOL = 0.05
INK, MUTED, GRID, BAND = "#0b0b0b", "#898781", "#e1e0d9", "#ecebe5"
COL = ["#2a78d6", "#eb6834", "#1baf7a"]                                          # fixed order = mesh order (same as 19f)

def render(path, centre, view):
    """close-up of the hex mesh around one crown, element edges visible, same camera for every mesh"""
    g = pv.read(path); hw = 1.3; box = g.extract_cells(np.flatnonzero((np.abs(g.cell_centers().points - centre) < hw).all(1)))   # whole hexes (no tet clipping)
    p = pv.Plotter(off_screen=True, window_size=(900, 760)); p.set_background("white")
    p.add_mesh(box.extract_surface(), color="#e8eef6", show_edges=True, edge_color="#1f3550", line_width=1.6)
    p.camera_position = [tuple(centre + 9 * view), tuple(centre), (0, 0, 1)]; p.enable_parallel_projection(); p.camera.parallel_scale = 0.95
    img = p.screenshot(); p.close(); return img

def main():
    ap=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device",default="evoque_44_ct")
    ap.add_argument("--meshes",nargs="+",default=["frame_hex_h185nl3", "frame_hex_h160nl2", "frame_hex_h145nl3"], help="coarse ... finest (last = reference)")
    ap.add_argument("--chosen",default="frame_hex_h185nl3")
    a=ap.parse_args(); dev=a.device; ref=len(a.meshes)-1; ich=a.meshes.index(a.chosen)
    Q=[air.study(dev,m) for m in a.meshes]; E=[m19.energy_forces(dev,m) for m in a.meshes]
    lab = [f"h {q['h']} mm\n{q['across_W']:.2f} across W\n{q['NL']} layers" for q in Q]
    dec = [("crimp force, rate-free (RRF)\n0.90-0.75 D0", "N", [e["crimp"]["0.90-0.75"]["rate_free"] for e in E]),
           ("release force, rate-free (COF)\n0.85-0.95 D0 (in-heart range)", "N", [e["release"]["0.85-0.95"]["rate_free"] for e in E]),
           ("frame strain LE p99\nat crimp end", "%", [100 * q["LE_p99_crimp"] for q in Q]),
           ("transformed (martensite) share\nat crimp end", "%", [100 * q["transformed"] for q in Q]),
           ("frame Mises p99\nat crimp end", "MPa", [q["Smises_p99_crimp"] for q in Q])]
    num = [("recovery after release\nLE p99", "%", [100 * q["LE_p99_end"] for q in Q], 1.0),
           ("hourglass ALLAE / IE\nat crimp end", "%", [100 * q["AE_IE_crimp_end"] for q in Q], 10.0),
           ("KE / IE at the end\nof the hold (at rest)", "%", [100 * q["KE_IE_hold_end"] for q in Q], 1.0)]
    worst=max(abs(v[ich]/v[ref]-1) for _,_,v in dec)
    fig = plt.figure(figsize=(18, 13.5), facecolor="white")
    g = fig.add_gridspec(3, 5, height_ratios=[1.25, 1.0, 1.0], hspace=0.62, wspace=0.42); gr = g[0, :].subgridspec(1, len(a.meshes), wspace=0.02)
    # (1) mesh renderings: one outer-frame crown (highest outer point), seen obliquely from outside -> in-plane quads + thickness layers
    v0 = pv.read(cfg.DEVICES / dev / f"{a.meshes[0]}.vtu"); P = v0.points; outer = np.asarray(v0.cell_data["part"]) == 0
    po = v0.extract_cells(np.flatnonzero(outer)).points; c = po[np.argmax(po[:, 2])] - np.array([0, 0, 0.5]); er = np.r_[c[:2] / np.linalg.norm(c[:2]), 0]
    view = er + 0.55 * np.cross([0, 0, 1.0], er) + 0.35 * np.array([0, 0, 1.0]); view /= np.linalg.norm(view)
    for i, (m, q) in enumerate(zip(a.meshes, Q)):
        ax = fig.add_subplot(gr[i]); ax.imshow(render(cfg.DEVICES / dev / f"{m}.vtu", c, view)); ax.axis("off")
        ax.set_title(f"{m.replace('frame_hex_', '')}{'  (chosen)' if i == ich else ''}\n{lab[i].replace(chr(10), ', ')}\n{q['hex']:,} hex / {q['nodes']:,} nodes",
                     fontsize=9.5, color=COL[i], loc="left", weight="bold" if i == ich else "normal")
    # decision QoIs bars and convergence line, +-5 % band around the finest mesh
    x=np.array([q["across_W"] for w in Q])
    for j, (t,u,v) in enumerate(dec):
        ax = fig.add_subplot(g[1, j]); r = v[ref]
        ax.axhspan(r * (1 - TOL), r * (1 + TOL), color=BAND, zorder=0)
        ax.bar(x, v, width=0.22, color=COL[:len(v)], zorder=2); ax.plot(x, v, "-", color=MUTED, lw=1, zorder=3)
        for xi, vi in zip(x, v):
            ax.text(xi, vi, f"{vi:.3g}", ha="center", va="bottom", fontsize=8.5, color=INK)
        d = v[ich] / r - 1; ax.set_title(f"{t}\nchosen vs finest {100 * d:+.1f} %  {'PASS' if abs(d) < TOL else '! FLAG'}", fontsize=9.5, loc="left")
        ax.set_ylim(0, max(v) * 1.22); ax.set_ylabel(u); ax.set_xticks(x, [f"{xi:.2f}" for xi in x], fontsize=8); ax.set_xlabel("elements across strut width", fontsize=8.5)
        ax.grid(axis="y", color=GRID, lw=0.5)
    #numerical check
    for j, (t,u,v,gate) in enumerate(num):
        ax = fig.add_subplot(g[2, j]); ax.bar(x, v, width=0.22, color=COL[:len(v)], zorder=2); ax.axhline(gate, color=INK, ls="--", lw=0.9)
        ax.text(x[0] - 0.15, gate, f" gate {gate:g} {u}", va="bottom", fontsize=8, color=INK)
        for xi, vi in zip(x, v):
            ax.text(xi, vi, f"{vi:.2g}", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_title(f"{t}\n{'all PASS' if max(v) < gate else '! FLAG'}", fontsize=9.5, loc="left"); ax.set_ylim(0, max(gate, max(v)) * 1.3)
        ax.set_ylabel(u); ax.set_xticks(x, [f"{xi:.2f}" for xi in x], fontsize=8); ax.set_xlabel("elements across strut width", fontsize=8.5); ax.grid(axis="y", color=GRID, lw=0.5)
    ax = fig.add_subplot(g[2, 3:]); ax.axis("off")
    for i, m in enumerate(a.meshes):
        ax.add_patch(plt.Rectangle((0.0, 0.86 - 0.1 * i), 0.04, 0.06, color=COL[i], transform=ax.transAxes)); ax.text(0.06, 0.89 - 0.1 * i, lab[i].replace("\n", ", "), fontsize=9, va="center", transform=ax.transAxes)
    ax.text(0.0, 0.5, f"DECISION: freeze {a.chosen.replace('frame_hex_', '')}\n- decision QoIs within {100 * worst:.1f} % of the finest mesh\n  (gate +-{100 * TOL:.0f} %, grey band) -> U_device = {100 * worst:.0f} %\n"
            f"- 3 layers through thickness (literature >= 3)\n- finest mesh exceeds the 250k-node licence cap in the heart\n"
            "- forces are RATE-FREE (frame energy / diameter):\n  raw plate forces carry mass-scaling x damping (see 19f)",
            fontsize=9.5, va="top", transform=ax.transAxes, color=INK, linespacing=1.4)
    fig.suptitle(f"{dev}: strut-mesh adequacy in air (frame only, crimp lam {cfg.CRIMP_LAMBDA_MAX}, identical timing and mass scaling for all meshes)",
                 fontsize=13, x=0.01, ha="left")
    out = cfg.RUNS / "_device" / dev / "mesh_study"; out.mkdir(exist_ok=True); fig.savefig(out / "mesh_adequacy.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    with open(out / "mesh_adequacy.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["QoI", "unit", "gate"] + a.meshes + ["chosen vs finest (%)"])
        for t, u, v in dec:
            w.writerow([t.replace("\n", " "), u, f"+-{100 * TOL:.0f} % vs finest"] + [f"{x_:.4g}" for x_ in v] + [f"{100 * (v[ich] / v[ref] - 1):+.1f}"])
        for t, u, v, gate in num:
            w.writerow([t.replace("\n", " "), u, f"< {gate:g}"] + [f"{x_:.4g}" for x_ in v] + [""])
    print(open(out / "mesh_adequacy.csv").read()); print("wrote", out / "mesh_adequacy.png")

if __name__=="__main__":
    main()

    