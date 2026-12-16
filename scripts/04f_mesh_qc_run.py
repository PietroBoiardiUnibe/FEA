"""
Mesh quality summary of ONE run (stage 0 or force BC): every meshed part before and after deployment, one PNG + json.

Usage: python 04f_mesh_qc_run.py --id SYN_0001 --level L3 --tag cen_hard_ramp0.2_fbc_ct [--npz path]
Reads : deploy_<level>_<tag>/<name>.inp (wall C3D10M), <name>_results.npz (05f), _info.json, .dat/.sta (Abaqus logs, if downloaded)
Writes: deploy_<level>_<tag>/post/<name>_meshqc.png + _meshqc.json

WALL (same indices and gates as the stage 0 case): SICN > 0.1, aspect p99 < 10, no inverted tet, J = V_end / V_0 > 0.2
(crushed tets), dihedral angles reported; undeformed vs end of hold. Added mass of the fixed mass scaling (EMSF).

FRAME (C3D8R hex): scaled Jacobian SJ (min over the 8 corners of the normalised corner triple product; 1 = cube, <= 0 = folded corner)
      undeformed / crimp end (most distorted state) / end of hold; gate: share of corner-folded hexes < 0.1 % (reduced integration uses the
      centroid Jacobian, which Abaqus checks itself: a run that finishes has none inverted at the centroid); variable mass-scaling factor.

SKIN (SFM3D4R, room skin): area ratio end/start (stretch of the envelope as the frame expands), no collapsed quad
"""

import argparse
import importlib.util
import json
import textwrap
from pathlib import Path
import matplotlib 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import fea_config as cfg
import native_post as nat

def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

m04, m13 = load("04_mesh_qc"), load("13_fields")
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
COL = dict(undeformed="#898781", crimp="#eb6834", end="#2a78d6")
VERDICT = dict(PASS=("PASS", "#e3f1e3"), FLAG=("! FLAG", "#fde9d9"), INFO=("info", "white"))
FOLD_MAX = 0.001                                                                                    # < 0.1 % hexes with a folded corner (C3D8R: centroid Jacobian decides; Abaqus aborts if it fails)
NB = [(1, 3, 4), (2, 0, 5), (3, 1, 6), (0, 2, 7), (7, 5, 0), (4, 6, 1), (5, 7, 2), (6, 4, 3)]      # hex corner -> its 3 edge neighbours (right-handed)
rows = []

def add(part, check, value, unit="",gate="", verdict="INFO"):
    rows.append(dict(part=part, check=check, value=value if isinstance(value, str) else float(value), unit=unit, gate=gate, verdict=verdict))

def hex_sj(X,H):
    """scaled Jacobian of every he element: min over corners of det[e1, e2, e3] with unit edge vectors"""
    sj=np.full(len(H),np.inf)
    for c, (i,j,k) in enumerate(NB):
        e = [X[H[:, n]] - X[H[:, c]] for n in (i, j, k)]; e = [v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-30) for v in e]
        sj = np.minimum(sj, np.einsum("ij,ij->i", np.cross(e[0], e[1]), e[2]))
    return sj

def quad_area(X,Q):
    return 0.5 * np.linalg.norm(np.cross(X[Q[:, 2]] - X[Q[:, 0]], X[Q[:, 3]] - X[Q[:, 1]]),axis=1)


def main():
    ap=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id",default="SYN_0001"); ap.add_argument("--level",default="L3"); ap.add_argument("--tag", required=True); ap.add_argument("--npz",default="")
    a=ap.parse_args();run = cfg.RUNS / a.id; name = f"{a.id}_{a.level}_{a.tag}"; dep = run / f"deploy_{a.level}_{a.tag}"
    Z = np.load(a.npz or dep / f"{name}_results.npz"); info = json.loads((dep / f"{name}_info.json").read_text()); lab = Z["labels"]
    fb = info.get("forcebc", {}); ph = info["time"].get("phases"); t = Z["times"]
    # wall
    Pw,T10=m13.read_wall(dep / f"{name}.inp");  T4 = T10[:, :4]; wrows = np.searchsorted(lab, np.arange(1, len(Pw) + 1))
    m0= m04.tet_metrics(Pw, T4); m1 = m04.tet_metrics(Pw + Z["U"][-1][wrows], T4); s0 = m04.summary(m0); s1 = m04.summary(m1, m0["V"])
    for st,s in (("undeformed",s0),("end of hold",s1)):
        add("wall", f"{st}: inverted tets", s["inverted"], "n", "= 0", "PASS" if s["inverted"] == 0 else "FLAG")
        add("wall", f"{st}: SICN min / p1", f"{s['sicn_min']:.3f} / {s['sicn_p1']:.3f}", "", f"> {m04.SICN_MIN:g}", "PASS" if s["sicn_min"] > m04.SICN_MIN else "FLAG")
        add("wall", f"{st}: aspect ratio p99 / max", f"{s['aspect_p99']:.2f} / {s['aspect_max']:.1f}", "", f"p99 < {m04.ASPECT_P99:g}", "PASS" if s["aspect_p99"] < m04.ASPECT_P99 else "FLAG")
        add("wall", f"{st}: dihedral min / max, share outside 5-170 deg", f"{s['dihedral_min']:.1f} / {s['dihedral_max']:.1f}, {s['dihedral_outside_pct']:.2f} %", "deg")
    add("wall", "end of hold: J = V_end / V_0 min / p1 (crushed tets)", f"{s1['J_min']:.3f} / {s1['J_p1']:.3f}", "", f"min > {m04.J_MIN:g}", "PASS" if s1["J_min"] > m04.J_MIN else "FLAG")
    if "elem_EMSF" in Z.files:
        e = Z["elem_EMSF"][-1][:, 0]; add("wall", "fixed mass scaling factor EMSF p50 / p99 / max", f"{np.median(e):.2f} / {np.percentile(e, 99):.2f} / {e.max():.1f}", "x")
    dist, mass = m04.abaqus_logs(dep, name)
    add("model", "Abaqus distorted elements (.dat, datacheck)", "n/a" if dist != dist else dist, "n", "reported")
    add("model", "added mass at the first increment (.sta)", "n/a" if mass != mass else mass, "%", "reported")
    if fb:
        add("model","model nodes", fb["model_nodes_approx"], "n", f"< {cfg.MAX_NODES}", "PASS" if fb["model_nodes_approx"] < cfg.MAX_NODES else "FLAG")

    # frame
    SJ={}
    if "frame_conn" in Z.files:
        H = np.searchsorted(lab, Z["frame_conn"]); X0 = Z["X0"]
        kc = int(np.argmin(np.abs(t - ph["release"][0]))) if ph else len(t) - 1
        for st, k in (("undeformed", None), ("crimp", kc), ("end", len(t) - 1)):
            SJ[st] = hex_sj(X0 if k is None else X0 + Z["U"][k], H)
        qc = fb.get("mesh_qc", {})
        add("frame", "mesh (02d): h / across W / layers", f"{qc.get('h')} mm / {qc.get('elements_across_width', 0):.2f} / {qc.get('NL')}", "", "frozen", "INFO")
        for st, lab_ in (("undeformed", "undeformed"), ("crimp", f"crimp end (t {t[kc]:.3g} s)"), ("end", "end of hold")):
            s=SJ[st]; inv=int((s<=0).sum())
            add("frame", f"{lab_}: SJ min / p1 / share < 0.2 / n corner-folded (SJ <= 0)", f"{s.min():.3f} / {np.percentile(s, 1):.3f} / {100 * (s < 0.2).mean():.2f} % / {inv}", "",
                f"folded < {100 * FOLD_MAX:g} %", "PASS" if inv / len(s) < FOLD_MAX else "FLAG")
        if "frame_EMSF" in Z.files:
            e = Z["frame_EMSF"][-1]; add("frame", "variable mass scaling factor EMSF p50 / p99 / max", f"{np.median(e):,.0f} / {np.percentile(e, 99):,.0f} / {e.max():,.0f}", "x", "reported (rate effect, see 19f)")
    # ---- room skin
    if "skin_conn" in Z.files:
        Q = np.searchsorted(lab, Z["skin_conn"]); A0, A1 = quad_area(Z["X0"], Q), quad_area(Z["X0"] + Z["U"][-1], Q); r = A1 / np.maximum(A0, 1e-12)
        add("skin", "area ratio end / start min / p1 / p50 / p99", f"{r.min():.3f} / {np.percentile(r, 1):.2f} / {np.median(r):.2f} / {np.percentile(r, 99):.2f}", "", "min > 0.05 (no collapsed quad)",
            "PASS" if r.min() > 0.05 else "FLAG")

    #native leaflets: C3D8 hexes + C3D6 wedges
    if nat.present(Z,info):
        g=nat.load(dep,name,Z); V0=nat.volume(g["P0"],g); amin,ratio=nat.bottom_quality(g["P0"],g); Fq=nat.frames(Z,g)
        add("leaflets","undeformed: elements (hex + wedge) | volume min | negative volumes",f"{g['n']:,} ({len(g['idx'].get(12,[])):,} + {len(g['idx'].get(13,[])):,}) | {V0.min():.4f} mm3 | {int((V0 <= 0).sum())}", "", "negative = 0", "PASS" if (V0 > 0).all() else "FLAG")
        add("leaflets", "undeformed: face angle min / p1 | edge ratio p99 / max", f"{amin.min():.1f} / {np.percentile(amin, 1):.1f} deg | {np.percentile(ratio, 99):.2f} / {ratio.max():.2f}", "", "reported")
        add("leaflets", "worst frame of the run: inverted wedges | volume ratio min", f"{int(Fq[:, 2].max())} | {Fq[:, 0].min():.2f}", "", "= 0 | > 0.2", "PASS" if (Fq[:, 2].max() == 0 and Fq[:, 0].min() > nat.J_MIN) else "FLAG")
        add("leaflets", "end of hold: inverted | ratio min / p1 | below 0.2", f"{int(Fq[-1, 2])} | {Fq[-1, 0]:.2f} / {Fq[-1, 1]:.2f} | {int(Fq[-1, 3])}", "", "inverted = 0", "PASS" if Fq[-1, 2] == 0 else "FLAG")

    flags = [f"{r_['part']}: {r_['check']}" for r_ in rows if r_["verdict"] == "FLAG"]
    shown = [r_ for r_ in rows if r_["verdict"] != "INFO"]                      # the picture: gated rows only (everything is in the json)

    fig = plt.figure(figsize=(19, 4.2 + 0.27 * len(shown)), facecolor="white")
    g = fig.add_gridspec(2, 3, height_ratios=[0.27 * len(shown) + 0.6, 3.6], hspace=0.25, wspace=0.22)
    ax = fig.add_subplot(g[0, :]); ax.axis("off")
    ax.set_title(f"{name}: mesh quality before / after deployment   |   " + ("ALL GATES PASS" if not flags else "! " + "; ".join(flags)), loc="left", fontsize=11, color=INK)
    cells = [[r_["part"], textwrap.shorten(r_["check"], 70), r_["value"] if isinstance(r_["value"], str) else f"{r_['value']:.4g}", r_["unit"], r_["gate"], VERDICT[r_["verdict"]][0]] for r_ in shown]
    T_ = ax.table(cellText=cells, colLabels=["part", "check", "value", "unit", "gate", "verdict"], loc="upper left", cellLoc="left", colLoc="left",
                  colWidths=[0.06, 0.42, 0.2, 0.05, 0.18, 0.07])
    T_.auto_set_font_size(False); T_.set_fontsize(8); T_.scale(1, 1.15)
    for (i, j), c in T_.get_celld().items():
        c.set_edgecolor(GRID); c.set_linewidth(0.6)
        if i == 0:
            c.set_facecolor("#f2f1ec"); c.set_text_props(weight="bold")
        elif j == 5:
            c.set_facecolor(VERDICT[shown[i - 1]["verdict"]][1])
    ax = fig.add_subplot(g[1, 0]); b = np.linspace(-0.05, 1, 60)
    ax.hist(m0["sicn"], b, color=COL["undeformed"], alpha=0.7, label="undeformed"); ax.hist(m1["sicn"], b, histtype="step", lw=1.6, color=COL["end"], label="end of hold")
    ax.axvline(m04.SICN_MIN, color=INK, ls="--", lw=0.8); ax.set_yscale("log"); ax.set_xlabel("wall SICN (1 = regular tet)"); ax.set_ylabel("tets")
    ax.legend(frameon=False, fontsize=8); ax.grid(color=GRID, lw=0.5); ax.set_title("wall element shape (gate SICN > 0.1)", loc="left", fontsize=10)
    ax = fig.add_subplot(g[1, 1]); J = m1["V"] / m0["V"]
    ax.hist(J, np.linspace(0, max(2.0, np.percentile(J, 99.9)), 60), color=COL["end"]); ax.axvline(m04.J_MIN, color=INK, ls="--", lw=0.8); ax.set_yscale("log")
    ax.set_xlabel("wall J = V_end / V_0"); ax.set_ylabel("tets"); ax.grid(color=GRID, lw=0.5); ax.set_title("wall volume change (gate J > 0.2: no crushed tet)", loc="left", fontsize=10)
    ax = fig.add_subplot(g[1, 2])
    if SJ:
        b = np.linspace(-0.1, 1, 60)
        for st in ("undeformed", "crimp", "end"):
            ax.hist(SJ[st], b, histtype="step" if st != "undeformed" else "stepfilled", alpha=0.7 if st == "undeformed" else 1, lw=1.6, color=COL[st],
                    label={"undeformed": "undeformed", "crimp": "crimp end", "end": "end of hold"}[st])
        ax.axvline(0.2, color=INK, ls="--", lw=0.8); ax.set_yscale("log"); ax.legend(frameon=False, fontsize=8)
        ax.set_xlabel("frame scaled Jacobian (1 = cube, <= 0 inverted)"); ax.set_ylabel("hexes"); ax.grid(color=GRID, lw=0.5)
    else:
        ax.axis("off"); ax.text(0.5, 0.5, "no frame in this run (stage-0 envelope)", ha="center", color=MUTED)
    ax.set_title("frame element shape: before / crimp end / end", loc="left", fontsize=10)
    post = dep / "post"; post.mkdir(exist_ok=True); fig.savefig(post / f"{name}_meshqc.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    (post / f"{name}_meshqc.json").write_text(json.dumps(dict(name=name, rows=rows, wall_before=s0, wall_after=s1), indent=1, default=float))
    for r_ in rows:
        print(f"{r_['part']:<6} {r_['check']:<58} {str(r_['value']):>28} {r_['unit']:<4} {r_['gate']:<22} {r_['verdict']}")
    print("FLAGS:", flags or "none"); print("wrote", post / f"{name}_meshqc.png")

if __name__ == "__main__":
    main()
