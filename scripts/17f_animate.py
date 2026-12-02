"""Animations and end state pictures for intuitive visualization of ONE run from it Paraview series to see deployment without Paraview

Usage: python 17f_animate.py --id SYN_0001 --level L3 --tag cen_hard_ramp0.2_fbc_ct
Reads : deploy_<level>_<tag>/post/paraview/*.pvd (13f), runs/<id>/<device_full folder>/device_full.json (valve axis)
Writes: deploy_<level>_<tag>/post/anim/  <name>_side.gif, <name>_axial.gif (whole run), <name>_end_side.png, <name>_end_axial.png (end of hold, with colour bars)

Views: SIDE= cut away camera perpendicular to valve axis
AXIAL= along the valve axis (atrial view), wall translucent. Fixed camera + fixed colour limits for the whole run (frames comparable).
Colours: wall |U| (mm, 0 .. p99 of the end state), frame max principal log strain (0-8 %, transformation starts at 0.64 %), anchors grey,
         stage-0 envelope orange (translucent), room skin green (axial view).
"""
import argparse
import json
import re
import numpy as np
from pathlib import Path
import pyvista as pv
import fea_config as cfg
pv.OFF_SCREEN=True

def series(pvd):
    """[(time, file)] of a .pvd collection"""
    return [(float(a), pvd.parent / b) for a, b in re.findall(r'timestep="([^"]+)" file="([^"]+)"', pvd.read_text())]

def phase_of(t, W):
    for ph, (a, b) in W.items():
        if a - 1e-9 <= t <= b + 1e-9:
            return ph
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", default="SYN_0001"); ap.add_argument("--level", default="L3"); ap.add_argument("--tag", required=True)
    ap.add_argument("--fps", type=int, default=6); ap.add_argument("--umax", type=float, default=0.0, help="wall |U| colour limit (mm); 0 = p99 of this run (set the same value for runs that are compared)")
    a = ap.parse_args(); run = cfg.RUNS / a.id; name = f"{a.id}_{a.level}_{a.tag}"; dep = run / f"deploy_{a.level}_{a.tag}"
    pvdir = dep / "post" / "paraview"; out = dep / "post" / "anim"; out.mkdir(parents=True, exist_ok=True)
    info = json.loads((dep / f"{name}_info.json").read_text())
    ck = dep / "post" / f"{name}_checks.json"; W = {k: tuple(v) for k, v in json.loads(ck.read_text())["windows"].items()} if ck.exists() else {}
    dname = info.get("forcebc", {}).get("device_full") or Path(info["device"]).parent.name
    T = np.array(json.loads((run / dname / "device_full.json").read_text())["device_to_world"]); o, ez = T[:3, 3], T[:3, :3] @ np.array([0.0, 0.0, 1.0])
    e1 = T[:3, :3] @ np.array([1.0, 0.0, 0.0])
    S = {p: series(pvdir / f"{p}.pvd") for p in ("wall", "frame", "envelope", "skin", "anchors") if (pvdir / f"{p}.pvd").exists()}
    n = len(S["wall"]); end = {p: pv.read(s[-1][1]) for p, s in S.items()}
    umax = a.umax or float(np.percentile(end["wall"]["U_mag_mm"], 99)) or 1.0
    eb=np.asarray(end["anchors"].point_data["bend_strain_pct"]) if "anchors" in end and "bend_strain_pct" in end["anchors"].point_data else np.zeros(1)
    emax = max(float(np.nanmax(eb)) if np.isfinite(eb).any() else 0.0, 0.1) # anchor strain colour limit: end-state max (fixed for the run)
    views = dict(side=dict(pos=o + 160 * e1, up=ez, cut=True), axial=dict(pos=o + 160 * ez, up=e1, cut=False))

    def scene(pl, M, t, bars):
        wall = M["wall"].extract_surface(nonlinear_subdivision=0)
        if v["cut"]:
            wall = wall.clip(normal=e1, origin=o, invert=True)
        pl.add_mesh(wall, scalars="U_mag_mm", cmap="Blues", clim=(0, umax), opacity=1.0 if v["cut"] else 0.35, show_scalar_bar=bars,
                    scalar_bar_args=dict(title="wall |U| (mm)", vertical=True, position_x=0.88, position_y=0.55, height=0.35, width=0.05))
        if "frame" in M:
            fr = M["frame"]; kw = dict(scalars="LE_maxP_pct", cmap="Oranges", clim=(0, 8)) if "LE_maxP_pct" in fr.cell_data else dict(color="#eb6834")
            pl.add_mesh(fr.extract_surface(), show_scalar_bar=bars and "scalars" in kw,
                        scalar_bar_args=dict(title="frame LE max princ. (%)", vertical=True, position_x=0.88, position_y=0.1, height=0.35, width=0.05), **kw)
        if "envelope" in M:                                                    # stage 0: the prescribed envelope (no frame)
            pl.add_mesh(M["envelope"].extract_surface(), color="#eb6834", opacity=0.6)
        if "anchors" in M:  # anchors coloured by bending strain at the arm surface (rigid tip inside the contact ball = NaN, grey; ball not drawn)
            an=M["anchors"]
            if "bend_strain_pct" in an.point_data:
                pl.add_mesh(an,scalars="bend_strain_pct",cmap="Greens", clim=(0, emax), nan_color="#7a7a74", show_scalar_bar=bars,
                            scalar_bar_args=dict(title="anchor bend. strain (%)", vertical=True, position_x=0.07, position_y=0.1, height=0.35, width=0.05))
            else:
                pl.add_mesh(an,color="#7a7a74")
        if "skin" in M and not v["cut"]:
            pl.add_mesh(M["skin"].extract_surface(), color="#1baf7a", opacity=0.25)
        pl.camera_position = [tuple(v["pos"]), tuple(o), tuple(v["up"])]; pl.camera.zoom(1.25)
        pl.add_text(f"{name}\nt = {t:.3f} s  {phase_of(t, W)}", position="upper_left", font_size=10, color="black")

    for vn, v in views.items():
        pl = pv.Plotter(off_screen=True, window_size=(1000, 800)); pl.set_background("white")
        pl.open_gif(str(out / f"{name}_{vn}.gif"), fps=a.fps)
        for k in range(n):
            M = {p: pv.read(s[min(k, len(s) - 1)][1]) for p, s in S.items()}
            pl.clear(); scene(pl, M, S["wall"][k][0], bars=False); pl.write_frame()
        pl.close()
        pl = pv.Plotter(off_screen=True, window_size=(1400, 1100)); pl.set_background("white")
        scene(pl, end, S["wall"][-1][0], bars=True); pl.screenshot(str(out / f"{name}_end_{vn}.png")); pl.close()
    print(f"{name}: {n} frames -> {out} (side + axial gif, end-state png)")

if __name__ == "__main__":
    main()