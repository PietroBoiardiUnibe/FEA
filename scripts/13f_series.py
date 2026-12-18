"""
ParaView time series animations of ONE run (stage o or force BC): every part, every output frame on the deformed geometry

Usage: python 13f_series.py --id SYN_0001 --level L3 --tag cen_hard_ramp0.2_fbc_ct [--npz path]
Reads : deploy_<level>_<tag>/<name>.inp (exact wall C3D10M mesh), <name>_results.npz (05f), <name>_info.json
Writes: deploy_<level>_<tag>/post/paraview/  wall.pvd, frame.pvd, skin.pvd (+ skirt.pvd, fabric.pvd), anchors.pvd  (+ the per-frame .vtu/.vtp files)
        Open all .pvd files in ParaView together: one time slider plays the whole deployment.

Wall   point data: U (mm, vector), U_mag_mm, CPRESS_kPa (contact pressure) | cell data (last element-output frame <= t): LE_maxP_pct, VM_kPa, SED_kPa, J
Frame  point data: U, U_mag_mm | cell data: LE_maxP_pct (max principal log strain), Mises_MPa, transformed (1 if LE > sL_S / E_A)
       + hourglass_mJ (ELASE: artificial strain energy of the hex, mJ = N mm; where the hourglass energy of the frame sits)
Fabric (03s decks): the PET fabric sheets (fabric_t0.vtp quads, node labels from info["fabric"]["node_label0"]) moved with U; point data U, U_mag_mm, sheet
       (0 outer skirt, 1 inner skirt, 2 atrial join, 3 ventricular join)
Skin / skirt point data: U, U_mag_mm.  Anchors: tubes (arm radius) + balls along the deformed beam centre lines (as 15).
Stage-0 runs (no frame): envelope.pvd = the driven device envelope (03 cuff.vtp, node labels 2,000,001 ...), so both BCs show their device side.
"""
import argparse
import importlib.util
import json
import numpy as np
from pathlib import Path
import vtk
import pyvista as pv
from vtkmodules.util.numpy_support import numpy_to_vtk
import fea_config as cfg
import native_post as nat

def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

m13, m15 = load("13_fields"), load("15_anchor_series")
LE_START = 350.0 / 54440.0
ANCHOR_T,ANCHOR_E_REAL=0.5, 50_000.0 # mm, MPa: the assumed arm section behind cfg.ANCHOR_E_EFF (0.5 x 1.0 mm nitinol, E 50 GPa); TBD microCT

def ugrid(P,conn,vtype,cell,point):
    g=vtk.vtkUnstructuredGrid(); pts=vtk.vtkPoints(); pts.SetData(numpy_to_vtk(np.ascontiguousarray(P),deep=True)); g.SetPoints(pts)
    ca=vtk.vtkCellArray()
    for c in conn:
        ca.InsertNextCell(len(c),[int(i) for i in c])
    if np.ndim(vtype)==0: g.SetCells(vtype,ca)
    else:
        ty=vtk.vtkUnsignedCharArray()
        for v in vtype: ty.InsertNextValue(int(v))
        g.SetCells(ty,ca)
    for data,arrs in ((g.GetCellData(), cell), (g.GetPointData(), point)):
        for nm,a in arrs.items():
            v=numpy_to_vtk(np.ascontiguousarray(a,dtype=np.float32),deep=True); v.SetName(nm); data.AddArray(v)
    return g

def write(obj,path):
    w=vtk.vtkXMLUnstructuredGridWriter() if isinstance(obj,vtk.vtkUnstructuredGrid) else vtk.vtkXMLPolyDataWriter()
    w.SetFileName(str(path)); w.SetInputData(obj); w.SetDataModeToBinary(); w.Write()

def pvd(path, items):
    path.write_text('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n<Collection>\n'
                    + "\n".join(f'<DataSet timestep="{t:.6g}" file="{f}"/>' for t, f in items) + "\n</Collection>\n</VTKFile>\n")

def curvature(C):
    """discrete curvature (1/mm) at every centre-line node: turning of the unit tangent per mean segment length (ends copy their neighbour)"""
    d=np.diff(C,axis=0); l=np.linalg.norm(d,axis=1); t=d/l[:,None]; k=np.zeros(len(C))
    k[1:-1] = np.linalg.norm(t[1:] - t[:-1], axis=1) / (0.5 * (l[:-1] + l[1:])); k[0], k[-1] = k[1], k[-2]; return k

def anchor_polydata(Cd,Cs,arm_r,ball_r,t_arm=ANCHOR_T,E_arm=ANCHOR_E_REAL):
    """tubes and balls of the deformed anchors (Cd) with bending strain/stress vs stress-free shapes (Cs); last node is the ball centre"""
    app=vtk.vtkAppendPolyData()
    for k, (P,P0) in enumerate(zip(Cd,Cs)):
        eps=np.abs(curvature(P)-curvature(P0))*t_arm/2; eps[np.linalg.norm(P0-P0[-1],axis=1)<ball_r]=np.nan
        pts=vtk.vtkPoints(); pts.SetData(numpy_to_vtk(np.ascontiguousarray(P[:-1]), deep=True))
        line=vtk.vtkPolyLine(); line.GetPointIds().SetNumberOfIds(len(P)-1)
        for i in range(len(P)-1):
            line.GetPointIds().SetId(i,i)
        cells=vtk.vtkCellArray(); cells.InsertNextCell(line); pl=vtk.vtkPolyData(); pl.SetPoints(pts); pl.SetLines(cells)
        for nm, v in (("bend_strain_pct", 100 * eps[:-1]), ("bend_stress_MPa", E_arm * eps[:-1])):
            arr=numpy_to_vtk(np.ascontiguousarray(v,dtype=np.float32),deep=True); arr.SetName(nm);pl.GetPointData().AddArray(arr)
        tube=vtk.vtkTubeFilter(); tube.SetInputData(pl); tube.SetRadius(arm_r); tube.SetNumberOfSides(16); tube.CappingOn(); tube.Update()
        ball = vtk.vtkSphereSource(); ball.SetCenter(*P[-1]); ball.SetRadius(ball_r); ball.SetThetaResolution(20); ball.SetPhiResolution(14); ball.Update()
        b=ball.GetOutput()
        for nm in ("bend_strain_pct","bend_stress_MPa"):
            arr = numpy_to_vtk(np.full(b.GetNumberOfPoints(), np.nan, np.float32), deep=True); arr.SetName(nm); b.GetPointData().AddArray(arr)
        for part in (tube.GetOutput(), b):
            arr = numpy_to_vtk(np.full(part.GetNumberOfCells(), k, np.int32), deep=True); arr.SetName("anchor"); part.GetCellData().AddArray(arr); app.AddInputData(part)
    app.Update(); return app.GetOutput()



def part_rows(lab,conn):
    """element connectivity in node LABELS-> local point ids + the result rows of those points"""
    u = np.unique(conn); rows = np.searchsorted(lab, u); return rows, np.searchsorted(u, conn)

def main():
    ap=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id",default="SYN_0001");ap.add_argument("--level",default="L3"); ap.add_argument("--tag",required=True);ap.add_argument("--npz",default="")
    a=ap.parse_args(); run=cfg.RUNS/a.id;  name = f"{a.id}_{a.level}_{a.tag}"; dep = run / f"deploy_{a.level}_{a.tag}"
    Z = np.load(a.npz or dep / f"{name}_results.npz"); info = json.loads((dep / f"{name}_info.json").read_text()); lab = Z["labels"]; t = Z["times"]
    out = dep / "post" / "paraview"; out.mkdir(parents=True, exist_ok=True)
    # wall (exact C3D10M mesh of the input; wall node labels 1..N)
    Pw, T10 = m13.read_wall(dep / f"{name}.inp"); wrows = np.searchsorted(lab, np.arange(1, len(Pw) + 1))
    cp_lab = Z["cpress_labels"] if "cpress" in Z.files else None
    et = Z["elem_times"] if "elem_times" in Z.files else np.zeros(0)
    erow = np.searchsorted(Z["elem_labels"], np.arange(1, len(T10) + 1)) if len(et) else None
    parts = {}
    for nm, key in (("frame", "frame"), ("skin", "skin"), ("skirt", "skirt")):
        if f"{key}_conn" in Z.files:
            parts[nm] = part_rows(lab, Z[f"{key}_conn"])
    fv=dep/"fabric_t0.vtp"
    if "fabric" in info and fv.exists():# 03s fabric: quads of fabric_t0.vtp; point i = node node_label0 + i
        F0 = pv.read(fv); parts["fabric"] = (np.searchsorted(lab, int(info["fabric"]["node_label0"]) + np.arange(F0.n_points)), F0.faces.reshape(-1, 5)[:, 1:])
        assert np.array_equal(lab[parts["fabric"][0]], int(info["fabric"]["node_label0"])+ np.arange(F0.n_points)), "fabric node labels missing in the results"

    if "frame" not in parts and info.get("expander_node0") and Path(info.get("device", "")).exists():       # stage 0: the driven envelope
        env = pv.read(info["device"]); parts["envelope"] = (np.searchsorted(lab, info["expander_node0"] + 1 + np.arange(env.n_points)), env.faces.reshape(-1, 5)[:, 1:])
    if "frame" in parts and "dev_times" in Z.files:
        srt = np.argsort(Z["frame_field_el"]); fmap = srt[np.searchsorted(Z["frame_field_el"][srt], Z["frame_el"])]   # frame_el order -> field rows
    anc = None
    ap_ = run / Path(info.get("anchors") or "x").parent.name / "anchors_beam.npz"          # the run tree's own device package (portable), else the recorded path
    if info.get("anchors") and (ap_.exists() or Path(info["anchors"]).exists()) and len(Z["anc_nodes"]):
        AB = np.load(ap_ if ap_.exists() else info["anchors"]); nA, sh, nid, anc = int(AB["n"]), float(AB["shift"]), m15.ANC_N0, []
        t_arm, E_arm = (float(AB["arm_t"]), cfg.NITI_SE["E_A"]) if "arm_t" in AB.files else (ANCHOR_T, ANCHOR_E_REAL)   # measured section (02e 9b), else assumed
        for k in range(nA):
            C0 = AB[f"C{k}"] - sh * AB[f"er{k}"]; anc.append((C0, np.searchsorted(lab, np.arange(nid + 1, nid + 1 + len(C0))))); nid += len(C0)
    g=nat.load(dep,name,Z) if nat.present(Z,info) else None
    if g is not None:
        V0=nat.volume(g["P0"],g); cpl = cp_lab >= nat.N0 if cp_lab is not None else None
    col={k: [] for k in ["wall"] + list(parts) +(["anchors"] if anc else []) + (["leaflets"] if g is not None else [])}
    for f, tf in enumerate(t):
        U = Z["U"][f].astype(float)
        Uw = U[wrows]; point = dict(U=Uw, U_mag_mm=np.linalg.norm(Uw, axis=1))
        if cp_lab is not None:
            cp = np.zeros(len(Pw)); m = cp_lab <= len(Pw); cp[cp_lab[m] - 1] = 1e3 * Z["cpress"][f][m]; point["CPRESS_kPa"] = cp
        cell = {}
        if len(et) and (et <= tf + 1e-9).any():
            ke = int(np.flatnonzero(et <= tf + 1e-9)[-1]); F = m13.fields(Z, ke)
            cell = {k: F[k][erow] for k in ("LE_maxP_pct", "VM_kPa", "SED_kPa", "J")}
        write(ugrid(Pw + Uw, T10, vtk.VTK_QUADRATIC_TETRA, cell, point), out / f"wall_{f:04d}.vtu"); col["wall"].append((tf, f"wall_{f:04d}.vtu"))
        for nm, (rows, loc) in parts.items():
            P0 = Z["X0"][rows]; Up = U[rows]; cell = {}
            vt = vtk.VTK_HEXAHEDRON if loc.shape[1] == 8 else vtk.VTK_QUAD
            if nm == "frame" and "dev_times" in Z.files:
                kd = int(np.argmin(np.abs(Z["dev_times"] - tf))); le = Z["frame_LEmax"][kd][fmap]
                cell = dict(LE_maxP_pct=100 * le, Mises_MPa=Z["frame_Smises"][kd][fmap], transformed=(le > LE_START).astype(float))
                cell |= dict(hourglass_mJ=Z["frame_ELASE"][kd][fmap]) if "frame_ELASE" in Z.files else {}
            point = dict(U=Up, U_mag_mm=np.linalg.norm(Up, axis=1)) | (dict(sheet=F0.point_data["sheet"].astype(float)) if nm == "fabric" else {})
            write(ugrid(P0 + Up, loc, vt, cell, point), out / f"{nm}_{f:04d}.vtu"); col[nm].append((tf, f"{nm}_{f:04d}.vtu"))
        if anc:
            write(anchor_polydata([C0 + U[i] for C0, i in anc], [AB[f"C{k}"] for k in range(len(anc))], float(AB["arm_r"]), float(AB["ball_r"]), t_arm, E_arm), out / f"anchors_{f:04d}.vtp"); col["anchors"].append((tf, f"anchors_{f:04d}.vtp"))
        if g is not None:
            Ul=U[g["rows"]]; P=g["P0"]+Ul; point=dict(U=Ul,U_mag_mm=np.linalg.norm(Ul,axis=1))
            if cp_lab is not None:
                cp = np.zeros(len(P)); cp[cp_lab[cpl] - nat.N0] = 1e3 * Z["cpress"][f][cpl]; point["CPRESS_kPa"] = cp
            cell = dict(sector=g["sector"], v_mm=g["v_mm"], volume_ratio=nat.volume(P, g) / V0)
            write(ugrid(P, g["cells"],g["types"], cell, point), out / f"leaflets_{f:04d}.vtu"); col["leaflets"].append((tf, f"leaflets_{f:04d}.vtu"))
    for k, items in col.items():
        pvd(out / f"{k}.pvd", items)
    print(f"{name}: {len(t)} frames -> {out} ({', '.join(f'{k}.pvd' for k in col)})")

if __name__ == "__main__":
    main()
    