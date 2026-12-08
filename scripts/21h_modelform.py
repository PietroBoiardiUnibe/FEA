"""21h: MODEL-FORM sensitivity figure of the wall-law UQ (end of hold), V&V 40 style.
Message: the CFD-domain GEOMETRY is robust to the wall law (inside the numerical band), the WALL LOADING is law-dominated
(orders of magnitude) -> geometry is the predictive output, loads are bounds / plausibility only.
x = QoI / QoI(nominal law) on a log axis, one row per QoI, grouped; shaded = numerical uncertainty band (U_num).
The spread (max/min) is taken over the LITERATURE laws only; the R1 placeholder is drawn hollow but not counted.
Inputs : compare_stage1/03_uq/uq_laws.json (21f) + each run's post/<name>_checks.json (07f, for rows not in uq_laws)
Writes : compare_stage1/03_uq/uq_modelform.png/.pdf/.json
Usage  : python 21h_modelform.py --nominal "HGO Wang"      (after the freeze: --nominal "Fung Kolawole")
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import fea_config as cfg

INK, INK2, MUTED, GRID, BAND = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#d9e6f5"
RCOL = ["#0b0b0b", "#2a78d6", "#eb6834", "#1baf7a"]          # same run colours as 21f (reference black)
MK = ["o", "s", "D", "^"]
# (group, label, source key, transform): the transform turns the stored number into a quantity whose RATIO is meaningful
# ("@" = read from the run's 07f checks.json instead of uq_laws.json)
ROWS = [("CFD-domain geometry", "annulus diameter (perimeter-derived)", "annulus perimeter-derived D (mm)", None),
        ("CFD-domain geometry", "frame radius at the widest band", "frame under-expansion (%)", lambda v: 1 - v / 100),
        ("CFD-domain geometry", "wall displacement |U| p99", "wall |U| p99 (mm)", None),
        ("CFD-domain geometry", "landing: min anchor clearance", "landing: min anchor clearance (mm)", None),
        ("sealing + contact", "wall contact area", "wall contact area (mm2)", None),
        ("sealing + contact", "seal gap, worst angle", "seal gap, worst angle (mm)", None),
        ("sealing + contact", "anchor bending strain max", "anchor bending strain max (%)", None),
        ("wall loading", "wall log strain p99", "wall log strain p99 (%)", None),
        ("wall loading", "contact pressure p99", "@wall contact pressure p99 / max (nodal)", None),
        ("wall loading", "radial force on the wall", "radial force on the wall (N)", None)]


def checks_value(run_dir, check):
    """first number of a 07f check row (a value like '6.5 / 21.3' gives 6.5)"""
    f = next((run_dir / "post").glob("*_checks.json"))
    r = next(r for r in json.loads(f.read_text())["rows"] if r["check"] == check)
    return float(str(r["value"]).split("/")[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", default="SYN_0001"); ap.add_argument("--level", default="L3")
    ap.add_argument("--nominal", default="HGO Wang", help="label (as in uq_laws.json) of the nominal law")
    ap.add_argument("--u", type=float, default=7.6, help="numerical band (%%): stage-0 U_num of the wall log strain p99 (12.84 +- 0.975 %%-pt)")
    ap.add_argument("--outdir", default="", help="default: compare_stage1/03_uq")
    a = ap.parse_args()
    cmp_ = cfg.RUNS / a.id / "compare_stage1" / "03_uq"; J = json.loads((cmp_ / "uq_laws.json").read_text())
    tags, labels = J["tags"], J["labels"]; inom = labels.index(a.nominal)
    lit = np.array(["placeholder" not in l for l in labels])          # literature laws: the only ones counted in the spread
    V = np.full((len(ROWS), len(tags)), np.nan)
    for i, (_, _, key, tr) in enumerate(ROWS):
        for j, t in enumerate(tags):
            v = checks_value(cfg.RUNS / a.id / f"deploy_{a.level}_{t}", key[1:]) if key.startswith("@") else J["qois"][t][key]
            V[i, j] = tr(v) if tr else v
    R = V / V[:, [inom]]                                              # ratio to the nominal law, row by row
    span = np.nanmax(V[:, lit], 1) / np.nanmin(V[:, lit], 1)
    fig, ax = plt.subplots(figsize=(9.6, 6.4), dpi=200)
    gap, ypos = 0.0, []
    for i, (g, *_r) in enumerate(ROWS):                               # extra space between groups
        if i and ROWS[i - 1][0] != g:
            gap += 0.6
        ypos.append(-i - gap)
    ypos = np.array(ypos)
    ax.axvspan(1 - a.u / 100, 1 + a.u / 100, color=BAND, lw=0, zorder=0)
    ax.axvline(1.0, color=INK2, lw=0.8, zorder=1)
    for i in range(len(ROWS)):
        ax.plot([np.nanmin(R[i, lit]), np.nanmax(R[i, lit])], [ypos[i]] * 2, color=GRID, lw=3.0, solid_capstyle="round", zorder=2)
        for j in range(len(tags)):
            nom = j == inom
            ax.scatter(R[i, j], ypos[i], s=46 if nom else 30, marker=MK[j % len(MK)], color=RCOL[j % len(RCOL)] if lit[j] else "white",
                       edgecolor=RCOL[j % len(RCOL)], lw=1.2, zorder=4 if nom else 3)
        s = span[i]
        txt = f"x{s:,.0f}" if s >= 10 else (f"x{s:.1f}" if s >= 1.5 else f"{100 * (s - 1):.1f} %")
        ax.text(1.02, ypos[i], txt, transform=ax.get_yaxis_transform(), va="center", fontsize=7.5, color=INK if s >= 1.5 else INK2)
    ax.set_xscale("log"); ax.set_xlim(min(0.5, np.nanmin(R) / 1.6), max(2.0, np.nanmax(R) * 1.6)); ax.set_yticks(ypos)
    ax.set_yticklabels([r[1] for r in ROWS], fontsize=8)
    for g in dict.fromkeys(r[0] for r in ROWS):
        i0 = next(i for i, r in enumerate(ROWS) if r[0] == g)
        ax.text(0.003, ypos[i0] + 0.55, g.upper(), transform=ax.get_yaxis_transform(), fontsize=7.2, color=MUTED, ha="left", va="bottom", fontweight="bold")
    ax.text(1.02, ypos[0] + 0.62, "spread\n(max/min)", transform=ax.get_yaxis_transform(), fontsize=6.8, color=MUTED, va="bottom")
    ax.set_xlabel(f"QoI / QoI of the nominal law ({a.nominal})  [log scale]", fontsize=8.5)
    ax.grid(axis="x", color=GRID, lw=0.5, which="both"); ax.tick_params(labelsize=7.5)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    hd = [plt.Line2D([], [], ls="", marker=MK[j % len(MK)], ms=6, mfc=RCOL[j % len(RCOL)] if lit[j] else "white", mec=RCOL[j % len(RCOL)],
                     label=l + (" (nominal)" if j == inom else "") + ("" if lit[j] else " - not a literature law, not in the spread"))
          for j, l in enumerate(labels)]
    hd.append(plt.Rectangle((0, 0), 1, 1, color=BAND, label=f"numerical uncertainty band +-{a.u:g} % (stage-0 U_num, wall log strain p99)"))
    fig.legend(handles=hd, loc="lower left", fontsize=7, frameon=False, ncol=2, bbox_to_anchor=(0.02, 0.0))
    fig.suptitle(f"Wall-law model-form sensitivity, end of hold ({a.id})\n"
                 "CFD-domain geometry is law-robust; wall loading is law-dominated (bounded, plausibility only)", x=0.02, ha="left", fontsize=9.5, color=INK)
    fig.tight_layout(rect=(0, 0.09, 0.96, 0.97))
    od = Path(a.outdir) if a.outdir else cmp_
    out = od / "uq_modelform"; fig.savefig(out.with_suffix(".png")); fig.savefig(out.with_suffix(".pdf"))
    tab = {ROWS[i][1]: dict(zip(labels, [float(x) for x in V[i]]), spread_literature_laws=float(span[i])) for i in range(len(ROWS))}
    out.with_suffix(".json").write_text(json.dumps(dict(nominal=a.nominal, u_band_pct=a.u, literature_laws=[l for l, k in zip(labels, lit) if k],
                                                        rows=tab), indent=1))
    print("\n".join(f"{k:40s} spread {v['spread_literature_laws']:.3g}" for k, v in tab.items()))


if __name__ == "__main__":
    main()