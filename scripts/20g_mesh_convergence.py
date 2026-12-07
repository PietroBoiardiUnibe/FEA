"""
Compact strut mesh convergence study (QoI against model size, three-grid GCI if admissible, spread band otherwise) complementing
the adequacy gate in air. Device crimped and released in air to isolate effects purely from boundary conditions.

Usage: python 20g_mesh_convergence.py --device evoque_44_ct --meshes frame_hex_h185nl3 frame_hex_h160nl2 frame_hex_h145nl3 --chosen frame_hex_h185nl3
Reads : runs/_device/<device>/air_<mesh>/ (03c --air + 05f) through 18f study() + 19f energy_forces()
Writes: runs/_device/<device>/mesh_study/mesh_convergence.png + .csv + .json

x axis= frame DoFs (3 x frame nodes, translational); every point is labelled with the IN-PLANE resolution (elements across the strut
width, which resolves the in-plane bending of the struts at the crowns = what crimping does) and
the layers through the thickness.
QoIs: bending driven (rate free Radial Resistive Force and Chronic Radial Force, crimp end LE p99, transformed share into martensite, Mises p99)
and numerical (recovery LE p99, hourglass).
Crimp end LE max is shown as descriptive only (single-element hot spot, mesh dependent by nature, never used for decisions).
Uncertainty, per QoI:  (stage-0 rules, 10_compare_runs.gci3): GCI only if every refinement ratio r >= 1.3 and the
triplet converges monotonically; otherwise the SPREAD BAND Fs x max |phi_i - phi_finest| (stage-0 rule for non-asymptotic triplets).

Also reported: chosen vs finest (the 20f adequacy gate, +-5 %).
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
import fea_config as cfg

def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(cfg.__file__).with_name(f"{name}.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

air,m19,s10=load("18f_air_study"), load("19f_mesh_justification"), load("10_compare_runs")
TOL,FS=0.05,1.25
INK, MUTED, GRID, BAND = "#0b0b0b", "#898781", "#e1e0d9", "#ecebe5"
COL = ["#2a78d6", "#eb6834", "#1baf7a"]

def uncertainty(v,N):
    """v,N ordered as given; returns (U in QoI units, method text, gci dict) with the finest=largest N"""
    o=np.argsort(N)[::-1]; f,n=[v[i] for i in o], [N[i] for i in o] # fine, medium and coarse by DoF counts
    g=s10.gci3(f,n,Fs=FS);spread=FS*max(abs(f[1]-f[0]), abs(f[2]-f[0]))
    if g["type"]=="converging" and g["r_ok"]:
        return g["uncertainty_pct"]/100*abs(f[0]),f"GCI p {g['p']:.2f}",g
    why= "r<1.3" if not g["r_ok"] else g["type"]
    return spread, f"spread band ({why})",g

def main():
    ap=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device",default="evoque_44_ct")
    ap.add_argument("--meshes", nargs="+", default=["frame_hex_h185nl3", "frame_hex_h160nl2", "frame_hex_h145nl3"])
    ap.add_argument("--chosen",default="frame_hex_h185nl3")
    a=ap.parse_args(); dev=a.device
    Q=[air.study(dev,m) for m in a.meshes]; E=[m19.energy_forces(dev,m) for m in a.meshes]
    dof=np.array([3*q["nodes"] for q in Q], float); ich=a.meshes.index(a.chosen); ifn=int(np.argmax(dof))
    lab=[f"{q['across_W']:.2f} across W, {q['NL']} layers" for q in Q]
    qois = [("RRF, rate-free 0.90-0.75 D0", "N", [e["crimp"]["0.90-0.75"]["rate_free"] for e in E], "bending"),
            ("COF, rate-free 0.85-0.95 D0", "N", [e["release"]["0.85-0.95"]["rate_free"] for e in E], "bending"),
          ("frame LE p99, crimp end", "%", [100 * q["LE_p99_crimp"] for q in Q], "bending"),
            ("transformed share, crimp end", "%", [100 * q["transformed"] for q in Q], "bending"),
            ("frame Mises p99, crimp end", "MPa", [q["Smises_p99_crimp"] for q in Q], "bending"),
            ("frame LE max, crimp end (hot spot)", "%", [100 * q["LE_max_crimp"] for q in Q], "descriptive"),
            ("recovery after release, LE p99", "%", [100 * q["LE_p99_end"] for q in Q], "gate 1"),
            ("hourglass ALLAE/IE, crimp end", "%", [100 * q["AE_IE_crimp_end"] for q in Q], "gate 10")]
    rows=[]
    fig,axs=plt.subplots(2,4,figsize=(19,9.6),facecolor="white"); o=np.argsort(dof)
    for ax, (t,u,v,kind) in zip(axs.flat, qois):
        v=np.array(v,float);U,how,g=uncertainty(list(v), list(dof)); fin=v[ifn]; dch=v[ich]/fin-1
        if kind.startswith("gate"):
            gate=float(kind.split()[1]); ax.axhline(gate,color=INK,ls="--",lw=0.9);ax.text(0.01, gate, f" gate {gate:g} {u}", va="bottom", fontsize=8, transform=ax.get_yaxis_transform())
            verdict = "PASS" if v.max() < gate else "! FLAG"; sub = f"all meshes {verdict} (absolute gate)"
        else:
            ax.axhspan(fin * (1 - TOL), fin * (1 + TOL), color=BAND, zorder=0, label="+-5 % of finest")
            ax.fill_between([dof.min() * 0.95, dof.max() * 1.05], fin - U, fin + U, color="#2a78d6", alpha=0.07, lw=0, label=f"U ({how})")
            verdict = "PASS" if abs(dch) < TOL else "! FLAG"
            sub = (f"chosen vs finest {100 * dch:+.1f} % ({verdict}); U {100 * U / abs(fin):.1f} % [{how}]" if kind == "bending"
                   else f"chosen vs finest {100 * dch:+.1f} % (descriptive: hot spot, not used)")
        ax.plot(dof[o], v[o], "-", color=MUTED, lw=1, zorder=2)
        for i in range(len(v)):
            ax.plot(dof[i], v[i], "o", ms=11 if i == ich else 8, color=COL[i % 3], mec=INK if i == ich else "none", mew=1.5, zorder=3)
            ax.annotate(f"{v[i]:.3g}", (dof[i], v[i]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, annotation_clip=True)
        ax.set_xscale("log"); ax.set_xticks(dof, [f"{d / 1e3:.0f}k" for d in dof], fontsize=8); ax.minorticks_off()
        ax.set_xlabel("frame DoF (3 x nodes)", fontsize=8.5); ax.set_ylabel(u); ax.grid(color=GRID, lw=0.5)
        if kind.startswith("gate"):
            ax.set_ylim(0, 1.35 * max(gate, v.max()))
        else:
            lo, hi = min(v.min(), fin - U), max(v.max(), fin + U); pad = 0.25 * (hi - lo + 1e-9); ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(f"{t}\n{sub}", fontsize=9, loc="left")
        rows.append(dict(qoi=t, unit=u, kind=kind, values=dict(zip(a.meshes, map(float, v))), chosen_vs_finest_pct=100 * dch, U=float(U), U_pct=100 * U / abs(fin),
                         method=how, r21=g["r21"], r32=g["r32"], R=g.get("R"), type=g["type"]))

    hand = [plt.Line2D([], [], marker="o", ls="none", color=COL[i % 3], mec=INK if i == ich else "none", ms=9,
                       label=f"{m.replace('frame_hex_', '')}{' (chosen)' if i == ich else ''}: {lab[i]}, {dof[i] / 1e3:.0f}k DoF") for i, m in enumerate(a.meshes)]
    fig.legend(handles=hand, loc="lower left", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.01, -0.01))
    r = rows[0]
    fig.suptitle(f"{dev}: strut-mesh convergence in air (frame only)  |  refinement ratios by DoF r21 {r['r21']:.2f}, r32 {r['r32']:.2f} "
                 f"(GCI needs >= 1.3: {'admissible' if min(r['r21'], r['r32']) >= 1.3 else 'NOT admissible -> stage-0 spread band'})\n"
                 "grey band = +-5 % of the finest mesh (20f adequacy gate, same 3-layer family)   |   blue band = U of the stage-0 rule over ALL three meshes "
                 "(includes the 2-layer variant = through-thickness sensitivity)", fontsize=11, x=0.01, ha="left")
    fig.subplots_adjust(top=0.87, bottom=0.13, left=0.05, right=0.99, hspace=0.62, wspace=0.28)
    out = cfg.RUNS / "_device" / dev / "mesh_study"; out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "mesh_convergence.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    (out / "mesh_convergence.json").write_text(json.dumps(dict(meshes=a.meshes, chosen=a.chosen, dof=dof.tolist(), labels=lab, rows=rows), indent=1, default=float))
    with open(out / "mesh_convergence.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["QoI", "unit", "kind"] + a.meshes + ["chosen vs finest (%)", "U (%)", "method", "R"])
        for r in rows:
            w.writerow([r["qoi"], r["unit"], r["kind"]] + [f"{r['values'][m]:.4g}" for m in a.meshes] + [f"{r['chosen_vs_finest_pct']:+.1f}", f"{r['U_pct']:.1f}", r["method"], f"{r['R']:.3g}" if r["R"] is not None and np.isfinite(r["R"]) else ""])
    print(open(out / "mesh_convergence.csv").read()); print("wrote", out / "mesh_convergence.png")

if __name__ == "__main__":
    main()
        