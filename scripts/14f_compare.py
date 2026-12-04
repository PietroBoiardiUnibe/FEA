"""
One comparison figure for any set of runs on the same heart + wall mesh: BC comparison, sensitivity analysis sweeps where applicable, and UQ laws for model form uncertainty.
he first tag is the REFERENCE. Simple to read: pictures + key QoIs only; every number goes to the csv/json.

Usage: python 14f_compare.py --tags cen_hard_ramp0.2_s0ct cen_hard_ramp0.2_fbc_ct --labels "R0 prescribed" "R1 force BC" --out 01_bc_comparison --stem R0_vs_R1
Reads : per run post/<name>_checks.json (07f), post/paraview/*.pvd (13f), <name>_results.npz, runs/<id>/mesh/<id>_wall_<level>.vtu (TV annulus),
        cfg.PLANS/<id>_plan.json (annulus frame), _stage0_vv/compare/07_uq_inputs/uq_inputs_*.json (carried wall U_num, optional)
Writes: runs/<id>/compare_stage1/<out>/<stem>.png + .csv + .json

Figure: (1) end of hold side view of every run, one wall |U
 scale; |dU| vs the reference (same wall mesh -> node-to-node difference)
        (2) key QoIs as % change vs the reference; grey band = numerical uncertainty carried (wall: stage-0 U_num; device force: U_device 5 %)
        (3) TV annulus ring: undeformed + every run; perimeter/area/eccentricity 
        Every value is read at the END OF THE HOLD.
"""

import argparse
import importlib
import json
import re
import csv
import matplotlib
import importlib.util
matplotlib.use("Agg")
import fea_config as cfg
import pyvista as pv
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

fc = load("fea_common")
pv.OFF_SCREEN = True
INK, MUTED, GRID, BAND = "#0b0b0b", "#898781", "#e1e0d9", "#ecebe5"
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]                     # fixed order = tag order
U_DEVICE = 5.0                                
# % on device force (19f)

QOIS = [("radial force on the wall (N)", "radial force on the wall, end of hold", 0, "radial_force_N", True),
        ("wall contact area (mm2)", "wall contact area, end of hold", 0, None, False),
        ("wall |U| p99 (mm)", "wall displacement |U|", 1, None, False),
        ("wall log strain p99 (%)", "wall max principal log strain", 2, "LE_maxP_pct_p99", False),
        ("penetration, end (mm)", "max penetration, end of hold", 0, "penetration_mm", False),
        ("frame under-expansion (%)", "under-expansion of the frame", 0, None, False),
        ("frame transformed share, crimp end (%)","frame share transformed",0,None,False),
        ("seal gap, worst angle (mm)","seal line",0,None,False),
        ("landing: min anchor clearance (mm)", "landing",0,None,False),
        ("anchor bending strain max (%)","anchor bending strain",0,None,False)]

RING = [("annulus perimeter stretch (%)", "perimeter_stretch_pct"), ("annulus area increase (%)", "area_increase_pct"), ("annulus eccentricity (%)", None)]   # 2nd = stage-0 U_num key (same definition)

def num(v, i):
    if not isinstance(v, str):
        return v if i == 0 else None
    x = re.findall(r"-?\d+\.?\d*(?:[eE]-?\d+)?", v.replace(",", "")); return float(x[i]) if len(x) > i else None

def last(pvd):
    f = re.findall(r'file="([^"]+)"', pvd.read_text()); return pv.read(pvd.parent / f[-1]) if f else None

def main():
    ap=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id",default="SYN_0001");ap.add_argument("--level",default="L3"); ap.add_argument("--tags",nargs="+",required=True)
    ap.add_argument("--labels",nargs="+",default=None); ap.add_argument("--out",default="01_bc_comparison"); ap.add_argument("--stem", default="comparison")
    ap.add_argument("--d_device",type=float,default=44.0, help="nominal device diameter (mm) for oversizing")
    a=ap.parse_args(); run = cfg.RUNS / a.id; labels = a.labels or a.tags; n = len(a.tags)
    out = run / "compare_stage1" / a.out; out.mkdir(parents=True, exist_ok=True)
    g = pv.read(run / "mesh" / f"{a.id}_wall_{a.level}.vtu"); tv = np.asarray(g.point_data["tv_annulus"]) == 1; ncor = g.n_points
    plan=json.loads((cfg.PLANS/ f"{a.id}_plan.json").read_text())
    uq = sorted((run / "_stage0_vv" / "compare" / "07_uq_inputs").glob("uq_inputs_*.json"))
    U0 = {k: 100 * v["U_num"] / abs(v["base"]) for k, v in json.loads(uq[0].read_text())["uq"].items()} if uq else {}
    R = []
    for tag in a.tags:
        name = f"{a.id}_{a.level}_{tag}"; dep = run / f"deploy_{a.level}_{tag}"; info = json.loads((dep / f"{name}_info.json").read_text())
        rows = {r["check"]: r for r in json.loads((dep / "post" / f"{name}_checks.json").read_text())["rows"]}
        Z = np.load(dep / f"{name}_results.npz"); lab = Z["labels"]; Ue = Z["U"][-1].astype(float)[np.searchsorted(lab, np.arange(1, ncor + 1))]
        pl = fc.axis_plan(plan, info.get("axis_offset_e1e2_mm")); sz = fc.annulus_sizing(g.points[tv], g.points[tv] + Ue[tv], pl, a.d_device)
        xy = np.c_[sz["r1"] * np.cos(sz["theta"]), sz["r1"] * np.sin(sz["theta"])]; ev = np.linalg.eigvalsh(np.cov((xy - xy.mean(0)).T))
        q = {lab_: next((num(r["value"], i) for c, r in rows.items() if c.startswith(key)), None) for lab_, key, i, _, _ in QOIS}
        q.update({RING[0][0]: sz["perimeter_stretch_pct"], RING[1][0]: sz["area_increase_pct"], RING[2][0]: 100 * (1 - np.sqrt(ev[0] / ev[1]))})
        q.update({"annulus perimeter-derived D (mm)": sz["post"]["Dp_mm"], "oversizing vs deformed annulus, perimeter (%)": sz["oversizing_vs_post"]["perimeter_derived_pct"]})
        flags = [c for c, r in rows.items() if r["verdict"] == "FLAG"]
        R.append(dict(tag=tag, name=name, dep=dep, q=q, U=Ue, sz=sz, flags=flags, info=info))
    # ---- figure
    fig = plt.figure(figsize=(5.2 * max(n + (1 if n == 2 else 0), 3), 10.5), facecolor="white")
    ncol = max(n + (1 if n == 2 else 0), 3); gs = fig.add_gridspec(2, ncol, height_ratios=[1.0, 0.95], hspace=0.18, wspace=0.05)
    T = np.array(json.loads((run / (R[0]["info"].get("forcebc", {}).get("device_full") or Path(R[0]["info"]["device"]).parent.name) / "device_full.json").read_text())["device_to_world"])
    o, ez, e1 = T[:3, 3], T[:3, :3] @ [0, 0, 1.0], T[:3, :3] @ [1.0, 0, 0]
    ends = [{p: last(r["dep"] / "post" / "paraview" / f"{p}.pvd") for p in ("wall", "frame", "envelope", "anchors") if (r["dep"] / "post" / "paraview" / f"{p}.pvd").exists()} for r in R]
    umax = max(float(np.percentile(e["wall"]["U_mag_mm"], 99)) for e in ends)

    def shot(M, scalars, clim, cmap, title):
        p = pv.Plotter(off_screen=True, window_size=(900, 800)); p.set_background("white")
        w = M["wall"].extract_surface(nonlinear_subdivision=0).clip(normal=e1, origin=o, invert=True)
        p.add_mesh(w, scalars=scalars, clim=clim, cmap=cmap, scalar_bar_args=dict(title=title, vertical=False, position_x=0.2, position_y=0.04, width=0.6, height=0.06))
        if "frame" in M: p.add_mesh(M["frame"].extract_surface(), color="#eb6834")
        if "envelope" in M: p.add_mesh(M["envelope"].extract_surface(), color="#eb6834", opacity=0.6)
        if "anchors" in M: p.add_mesh(M["anchors"], color="#7a7a74")
        p.camera_position = [tuple(o + 160 * e1), tuple(o), tuple(ez)]; p.camera.zoom(1.3); img = p.screenshot(); p.close(); return img

    for k, (r, e) in enumerate(zip(R, ends)):
        ax = fig.add_subplot(gs[0, k]); ax.imshow(shot(e, "U_mag_mm", (0, umax), "Blues", "wall |U| (mm)")); ax.axis("off")
        ax.set_title(f"{labels[k]}{'  (reference)' if k == 0 else ''}\n" + ("all gates PASS" if not r["flags"] else f"! {len(r['flags'])} FLAG(s): see run summary"), fontsize=9.5, loc="left")
    if n == 2:                                                                     # difference map on the second run's geometry
        M = dict(ends[1]); w = M["wall"].copy(); d = np.linalg.norm(R[1]["U"] - R[0]["U"], axis=1)
        dU = np.zeros(w.n_points); dU[:ncor] = d; w["dU_mm"] = dU; M["wall"] = w
        ax = fig.add_subplot(gs[0, 2]); ax.imshow(shot(M, "dU_mm", (0, float(np.percentile(d, 99)) or 1), "Purples", "|dU| (mm)")); ax.axis("off")
        ax.set_title("difference |dU| vs the reference\n(same wall mesh, node to node)", fontsize=9.5, loc="left")
    # (2) % change vs reference
    ax = fig.add_subplot(gs[1, : ncol - 1]); keys = [l for l, *_ in QOIS] + [l for l, _ in RING]
    keys = [k for k in keys if R[0]["q"].get(k) not in (None, 0) and any(r["q"].get(k) is not None for r in R[1:])]
    ub = {l: (U0.get(uk, 0.0) + (U_DEVICE if dev else 0.0)) for l, _, _, uk, dev in QOIS}; ub.update({l: U0.get(uk, 0.0) for l, uk in RING if uk}); y = np.arange(len(keys))[::-1]
    for yy, k in zip(y, keys):
        b = ub.get(k, 0.0)
        if b: ax.add_patch(plt.Rectangle((-b, yy - 0.35), 2 * b, 0.7, color=BAND, lw=0, zorder=0))
        for j, r in enumerate(R[1:], 1):
            v = r["q"].get(k)
            if v is not None:
                ax.plot(100 * (v - R[0]["q"][k]) / abs(R[0]["q"][k]), yy + 0.12 * (j - (n - 1) / 2 - 0.5), "o", ms=8, color=COL[j], label=labels[j] if yy == y[0] else None)
    ax.axvline(0, color=MUTED, lw=0.8); ax.set_yticks(y, [f"{k}   [{R[0]['q'][k]:.3g}]" for k in keys], fontsize=9)
    ax.set_xlabel(f"change vs {labels[0]} (%)      [ ] = reference value      grey band = numerical uncertainty carried")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("key QoIs at the end of the hold", loc="left", fontsize=10)
    # (3) annulus ring
    ax = fig.add_subplot(gs[1, ncol - 1], projection="polar"); sz0 = R[0]["sz"]; th = np.r_[sz0["theta"], sz0["theta"][:1]]
    ax.plot(th, np.r_[sz0["r0"], sz0["r0"][:1]], color=MUTED, lw=1.2, ls="--", label="undeformed")
    for j, r in enumerate(R):
        ax.plot(np.r_[r["sz"]["theta"], r["sz"]["theta"][:1]], np.r_[r["sz"]["r1"], r["sz"]["r1"][:1]], color=COL[j], lw=1.6, label=labels[j])
    rr = np.concatenate([sz0["r0"]] + [r["sz"]["r1"] for r in R]); ax.set_ylim(rr.min() - 2, rr.max() + 1); ax.set_rlabel_position(100)
    ax.set_title("TV annulus ring (radius, mm; zoomed)", fontsize=10, pad=14); ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.85, 1.12)); ax.tick_params(labelsize=7)
    fig.suptitle(f"{a.id}: {a.stem.replace('_', ' ')}  (end of hold)", fontsize=13, x=0.01, ha="left")
    fig.savefig(out / f"{a.stem}.png", dpi=120, bbox_inches="tight"); plt.close(fig)
    allk = list(dict.fromkeys(k for r in R for k in r["q"]))
    with open(out / f"{a.stem}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["QoI", "U band (%)"] + labels + [f"{l} vs {labels[0]} (%)" for l in labels[1:]])
        for k in allk:
            v = [r["q"].get(k) for r in R]
            w.writerow([k, f"{ub.get(k, 0):.1f}"] + ["" if x is None else f"{x:.4g}" for x in v]
                       + ["" if (x is None or not v[0]) else f"{100 * (x - v[0]) / abs(v[0]):+.1f}" for x in v[1:]])
    (out / f"{a.stem}.json").write_text(json.dumps(dict(tags=a.tags, labels=labels, qois={r["tag"]: r["q"] for r in R}, flags={r["tag"]: r["flags"] for r in R},
                                                        u_band_pct=ub, u_num_source=str(uq[0]) if uq else None), indent=1, default=float))
    print(open(out / f"{a.stem}.csv").read()); print("wrote", out / f"{a.stem}.png")

if __name__ == "__main__":
    main()