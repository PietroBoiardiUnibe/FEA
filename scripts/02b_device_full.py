"""
Full EVOQUE-like device for one heart = polymeric cuff contact surface (expander) + nine compliant under bending loading conditions J anchors on ventricular sides
modelled as beam centre lines and ball tips.
Geometry is decided in this script while script 03 translates it into Abaqus-readable keywords.

Sizing: IFU size from the table. CT device package (--device, 02e): one package PER IFU SIZE built with the MEASURED EVOQUE size rule
(inner frame, sections, height fixed; outer frame + anchors radial) -> used as is (s = 1), its size must equal the IFU size.
Replica STL (frozen stage 0, no --device): isotropic scale s = D/44.

Landing: anchor-referenced. The device moves along the TV axis to the most atrial position at which every anchor k lies >= c_k VENTRICULAR of the
local planned annulus height z_ring(theta): z_shift = min_k [ min_v (z_dev(v) - z_ring(theta_v)) - c_k ].
RULE (default, cfg.LANDING_RULE, fitted on 3 hearts / 27 anchors): c_k = C0 + SLOPE * max(d_k, 0), d_k = depth of anchor k's final arm + ball inside the
UNDEFORMED wall (deep septal anchors lose more clearance in the FEA). d_k depends on z_shift -> fixed-point iteration. --clearance c = one fixed c for every
anchor (the c 1.75 calibration runs).

Anchors:  centre lines resampled at ~cfg.ANCHOR_ELEM*s (B31 beams), ball centre = last node. Built in the DEPLOYED, stress-free shape and started
          shifted radially INWARD by ONE common shift (smallest that puts every arm/ball point >= cfg.START_CLEAR mm inside the blood pool);
          FEA moves the root back out via a prescribed radial translation displacement while the arm bends freely against wall and cuff.

Cuff: crimped radially about the axis. Start crimp = the plan crimp (R0 / widest radius), reduced if needed so that the crimped
          cuff starts >= cfg.CUFF_START_GAP mm INSIDE every anchor arm (anchors cannot pass through the skirt: anchor-cuff contact) and inside the blood pool.


Writes    runs/<id>/device_full/cuff.vtp (expander format: crimped points, quads, 'final', 'displacement'), anchors_beam.npz, device_full.json
Usage     python 02b_device_full.py --id SYN_0001 [--clearance 1.75]          (shapeworks env: trimesh + pymeshlab)
"""
import argparse
import json
import importlib.util
from pathlib import Path
import numpy as np
import pymeshlab
import trimesh
import vtk
from fea_common import axis_plan, contour_centre, ring_about
import fea_config as cfg

#anchor geometry measured on the package for the device
N_ANCHOR=9
ANCHOR_DEG0, ANCHOR_STEP=10.0,40.0
ARM_D,BALL_D=2.4,4.8 # arm tube and ball diameters (mm, 44 model)
Z_NAT_TO_PKG = 16.7943 
ANCHOR_PATH_NAT=[(14.6, 2.6), (16.0, 1.6), (18.5, 1.25), (21.0, 1.25), (23.2, 1.9), (24.4, 3.6), (24.7, 6.0), (24.7, 10.0), (24.7, 13.6)]  # (r, z)
NTHETA=120 # cuff angular resolution

def load_module(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

# anchor geometry
def anchor_path(theta_deg,dev=None,s=1.0):
    """J-arm centre line (root on the ventricular cap-> out under the cuff-> back toward the atrium) + ball centre 2 mm beyond the arm end.
     The measured control polyline is smoothed and resampled at equal arc length.
     dev = anchors.npz of a device package (02e microCT): its measured centre line (x s) + ball centre, rotated to theta_deg.
     The MEASURED ball keeps its size at every s: centre = s * tip - r_ball * tip_dir (far side of the ball = scaled measured tip)."""
    if dev is not None:
        a= np.radians(theta_deg - float(dev["angle0_deg"]));R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
        P, rb = s * np.asarray(dev["path"], float), float(dev["ball_r"])
        bc = s * np.asarray(dev["tip"], float) - rb * np.asarray(dev["tip_dir"], float) if "tip" in dev else s * np.asarray(dev["ball_c"], float)
        inside=np.linalg.norm(P-bc,axis=1)<rb # scanned arm points inside the rigid ball
        i_in=int(np.argmax(inside)) if inside.any() else len(P) # the arm ENDS where it enters the ball
        return np.vstack([P[:i_in], bc[None]]) @ R.T                               # ... then straight to the ball centre (no fold-back past the tip)
    P = np.array([(r, Z_NAT_TO_PKG - z) for r, z in ANCHOR_PATH_NAT], float)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); sm = []
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]; t = np.linspace(0, 1, 14, endpoint=False)[:, None]
        sm.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    P = np.vstack(sm + [P[-1:]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]); ss = np.linspace(0, s[-1], 90)
    rz = np.stack([np.interp(ss, s, P[:, 0]), np.interp(ss, s, P[:, 1])], 1)
    er = np.array([np.cos(np.radians(theta_deg)), np.sin(np.radians(theta_deg)), 0.0])
    path = rz[:, 0:1] * er + rz[:, 1:2] * np.array([0, 0, 1.0])
    ball_c = path[-1] + (path[-1] - path[-6]) / np.linalg.norm(path[-1] - path[-6]) * 2.0
    return np.vstack([path, ball_c])

def tube(path, radius, nseg=24):
    """Closed tube along a polyline (parallel-transport frames, triangle-fan end caps)."""
    P = np.asarray(path, float); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    ref = np.array([0, 0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    n = np.cross(T[0], ref); n /= np.linalg.norm(n); frames = []
    for t in T:
        n = n - np.dot(n, t) * t; n /= np.linalg.norm(n); frames.append((n.copy(), np.cross(t, n)))
    a = np.linspace(0, 2 * np.pi, nseg, endpoint=False)
    V = np.concatenate([p + radius * (np.cos(a)[:, None] * f[0] + np.sin(a)[:, None] * f[1]) for p, f in zip(P, frames)])
    F = []
    for i in range(len(P) - 1):
        for j in range(nseg):
            j2 = (j + 1) % nseg; A, B, C, D = i * nseg + j, i * nseg + j2, (i + 1) * nseg + j2, (i + 1) * nseg + j
            F += [[A, B, C], [A, C, D]]
    c0, c1 = len(V), len(V) + 1; V = np.vstack([V, P[0], P[-1]]); e = (len(P) - 1) * nseg
    for j in range(nseg):
        j2 = (j + 1) % nseg; F += [[c0, j2, j], [c1, e + j, e + j2]]
    M = trimesh.Trimesh(V, np.array(F), process=True); trimesh.repair.fix_normals(M)
    return M

def to_trimesh(ms):
    cm=ms.current_mesh(); M=trimesh.Trimesh(cm.vertex_matrix(), cm.face_matrix(), process=True); trimesh.repair.fix_normals(M)
    return M

def anchor_surface(theta_deg,s,dev=None):
    """closed anchor body as arm tube U ball at angle theta, scaled by s, re-meshed isotropically to  ~cfg.ANCHOR_ELEM*s.
    Built at ANCHOR_DEG0 and rotated into place.Used for the LANDING (every surface vertex counts) and the start-position checks; the FEA itself uses the beam centre lines.
    """
    path=anchor_path(ANCHOR_DEG0,dev,s) if dev is not None else anchor_path(ANCHOR_DEG0); arm_rad,ball_rad=(float(dev["arm_r"])*s, float(dev["ball_r"])) if dev is not None else (ARM_D/2,BALL_D/2)
    ball=trimesh.creation.icosphere(subdivisions=3,radius=ball_rad); ball.apply_translation(path[-1])
    ms=pymeshlab.MeshSet()

    for m in (tube(path[:-1] if dev is not None else path,arm_rad),ball):
        ms.add_mesh(pymeshlab.Mesh(np.asarray(m.vertices,float),np.asarray(m.faces,np.int32)))
    ms.generate_boolean_union(first_mesh=0, second_mesh=1)
    A=to_trimesh(ms)
    A.apply_transform(trimesh.transformations.rotation_matrix(np.radians(theta_deg-ANCHOR_DEG0),[0 , 0 , 1]))
    A.apply_scale(1.0 if dev is not None else s)                                 # replica: built at 44 and scaled (frozen stage 0)
    ms=pymeshlab.MeshSet(); ms.add_mesh(pymeshlab.Mesh(np.asarray(A.vertices,float),np.asarray(A.faces,np.int32)))
    edge=cfg.ANCHOR_ELEM*s
    ms.meshing_isotropic_explicit_remeshing(iterations=6, targetlen=pymeshlab.PureValue(edge) if hasattr(pymeshlab, "PureValue") else pymeshlab.AbsoluteValue(edge))
    A = to_trimesh(ms)
    assert A.is_watertight, f"anchor at {theta_deg} deg not watertight after remeshing"
    return A

def skin_profile(dev_dir,s):
    """Device package (02e): room-skin (r, z) profile from skirt.npz Xk (structured rows, axisymmetric), atrial -> ventricular, x s,
    resampled every 1 mm like the replica expander; widest-band middle (r >= max - 0.1) = the landing reference."""
    X=np.load(dev_dir/"skirt.npz")["Xk"]; nt=int(np.sum(np.isclose(X[:, 2], X[0, 2], atol=1e-6)))
    P = np.c_[np.hypot(X[::nt, 0], X[::nt, 1]), X[::nt, 2]] * s; P = P[np.argsort(P[:, 1])]
    arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))]); ss = np.linspace(0, arc[-1], max(int(round(arc[-1])), 2) + 1)
    prof = np.stack([np.interp(ss, arc, P[:, 0]), np.interp(ss, arc, P[:, 1])], 1); band = prof[prof[:, 0] >= prof[:, 0].max() - 0.1, 1]
    return prof, 0.5*(band.min() + band.max())



def main():
    ap=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id",default="SYN_0001")
    ap.add_argument("--clearance",type=float,default=None, help="FIXED c (mm) for every anchor (reproduces the c 1.75 runs); default = cfg.LANDING_RULE per anchor")
    ap.add_argument("--capture",type=float,default=None,help="CAPTURE landing (native-leaflet trial; mm between the leaflet free edge and the root centre line): every anchor ROOT "
                    "(arm -> frame junction) >= H_k + margin VENTRICULAR of the local annulus, H_k = nominal native-leaflet height at the anchor angle "
                    "(03l geometry: semilunar, Sukumaran sector fractions from the anteroseptal commissure, scaled by perimeter / 132 mm), so the "
                    "leaflet is captured between frame and arm ATRIAL of the frame junction (no pinch at the inner leg); the default rule still applies")
    ap.add_argument("--axis", default=cfg.AXIS_RULE, choices=("centroid","perimeter","mec"), help="cuff axis rule (default: clinical CT convention)")
    ap.add_argument("--device",default="",help="device package with anchors.npz + skirt.npz (02e, e.g. evoque_44_ct); empty = replica STL (frozen stage 0)")
    a=ap.parse_args()
    d02=load_module("02_device")
    dev=dict(np.load(cfg.DEVICES/a.device/"anchors.npz")) if a.device else None # device package anchors (02e) or the replica path
    out=cfg.RUNS/a.id/(f"device_full_{a.device}" if a.device else "device_full"); out.mkdir(parents=True, exist_ok=True)  
    plan=json.loads((cfg.PLANS/ f"{a.id}_plan.json").read_text())
    off=contour_centre(plan,a.axis); plan=axis_plan(plan,off); fr=plan["frame"] # the CUFF axis: placement, anchors, crimp about it
    print(f"cuff axis rule '{a.axis}': {np.linalg.norm(off):.2f} mm from the 07b centre at {np.degrees(np.arctan2(off[1], off[0])) % 360:.0f} deg")
    c, n, e1, e2 = (np.array(fr[k]) for k in ("centre", "normal", "e1", "e2"))
    assert np.dot(np.cross(e1, e2), n) > 0, "annulus frame must be right-handed"

    #sizing from device real IFU and the skirt contact surface in DEVICE coordinates
    m=None if a.device else d02.measure(cfg.EVOQUE)
    size,note=d02.choose_size(plan["d_perim_mm"], plan["d_max_mm"], cfg.SIZING_PHASE)
    print(f"{a.id}: d_perim {plan['d_perim_mm']:.1f} mm, d_max {plan['d_max_mm']:.1f} mm ({cfg.SIZING_PHASE}) -> EVOQUE {size} mm: {note}")
    if size is None:
        raise SystemExit(f"FLAG {a.id}: no IFU size ({note}) -> not deployed")
    if a.device:
        size_pkg= float(json.loads((cfg.DEVICES / a.device / "device.json").read_text())["size_mm"])
        if abs(size_pkg-size)>1e-6:
             raise SystemExit(f"{a.id}: IFU size {size} mm but package {a.device} is {size_pkg:g} mm -> build it first: "
                             f"python 02e_device_microct.py --size {size} --out evoque_{size}_ct_lc")
        s = 1.0
    else:
        s=size/44.0
    prof,z_mid=skin_profile(cfg.DEVICES/a.device,s) if a.device else d02.expander_profile(m,size,cfg.NATIVE_LEAFLET_THICKNESS)[:2]
    th=np.linspace(0,2*np.pi, NTHETA, endpoint=False); npf=len(prof)
    cuff = np.stack([prof[:, 0][None, :] * np.cos(th)[:, None], prof[:, 0][None, :] * np.sin(th)[:, None],
                     np.broadcast_to(prof[:, 1], (NTHETA, npf))], -1).reshape(-1, 3)
    quads = np.array([[j * npf + i, ((j + 1) % NTHETA) * npf + i, ((j + 1) % NTHETA) * npf + i + 1, j * npf + i + 1]
                      for j in range(NTHETA) for i in range(npf - 1)])
    angles=[ANCHOR_DEG0+ANCHOR_STEP*k for k in range(N_ANCHOR)]
    anchors=[anchor_surface(ang,s,dev) for ang in angles]
    #landing anchor referenced
    ring_th, ring_z=ring_about(plan, off)  # annulus height against the angle about the CUFF axis
    zring=lambda t: np.interp(np.mod(t,2*np.pi), ring_th, ring_z, period=2*np.pi)
    lowest = np.array([float(np.min(A.vertices[:, 2] - zring(np.arctan2(A.vertices[:, 1], A.vertices[:, 0])))) for A in anchors])  # per anchor: deepest vertex vs the local annulus at z_shift 0
    z_shift = 0.0                                                         # set by the landing rule below (place() reads it at call time)

    
    def place(P,f=1.0):
        #device to heart; f =radial crimp about the axis, unchanged
        P=np.asarray(P,float)*np.array([f,f,1.0])
        return c+np.outer(P[:,0],e1)+np.outer(P[:,1],e2)+np.outer(P[:,2]-z_shift,n)
    r_=vtk.vtkXMLPolyDataReader(); r_.SetFileName(str(cfg.HEARTS/f"{a.id}_RH.vtp")); r_.Update()
    dist = vtk.vtkImplicitPolyDataDistance(); dist.SetInput(r_.GetOutput())   # signed distance to the SSM wall (< 0 = blood pool)
    sd=lambda P: np.array([dist.EvaluateFunction(p) for p in P])
    radial = lambda P: np.linalg.norm((P - c) - np.outer((P - c) @ n, n), axis=1)
    # COMPLIANT ANCHORS: beam centre lines (final = deployed, stress-free), ONE common inward start shift
    arm_r, ball_r = (float(dev["arm_r"]) * s, float(dev["ball_r"])) if dev is not None else (ARM_D / 2 * s, BALL_D / 2 * s)
    ball = trimesh.creation.icosphere(subdivisions=2, radius=ball_r)
    paths = []
    for ang in angles:
        P = anchor_path(ang,dev,s) if dev is not None else anchor_path(ang)*s
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        ne = max(int(round(arc[-1] / (cfg.ANCHOR_ELEM * s))), 4); ss = np.linspace(0, arc[-1], ne + 1)
        paths.append(np.stack([np.interp(ss, arc, P[:, i]) for i in range(3)], 1))   # resampled centre line, last node = ball centre
    depth = lambda: np.array([max(sd(place(Cd)[:-1]).max() + arm_r, sd(place(np.asarray(ball.vertices) + Cd[-1])).max()) for Cd in paths])  # final arm+ball deepest in the UNDEFORMED wall (> 0 = tissue)

    # LANDING (anchor-referenced): every anchor k sits >= c_k VENTRICULAR of the local planned annulus, z_shift = min_k [lowest_k - c_k].
    # RULE (default): c_k = C0 + SLOPE * max(d_k, 0); d_k depends on the landing -> fixed point (slope < 1: converges in a few passes)
    C0, SLOPE = cfg.LANDING_RULE
    c_k = np.full(N_ANCHOR, a.clearance if a.clearance is not None else C0)
    for it in range(1, 21):
        z_shift = float(np.min(lowest - c_k)); d_k = depth()
        if a.clearance is not None:
            break
        c_new = C0 + SLOPE * np.clip(d_k, 0.0, None)
        if np.abs(c_new - c_k).max() < 0.01:
            break
        c_k = c_new

    cap_note=None
    if a.capture is not None: # capture landing: anchors below the nominal leaflet free edge
        L3 = load_module("03l_native_inp"); OJ = json.loads((cfg.HEARTS.parent / "openings" / f"{a.id}.json").read_text())
        ang_o = lambda k: float(np.degrees(np.arctan2((np.array(OJ[k]["centre_mm"]) - c) @ e2, (np.array(OJ[k]["centre_mm"]) - c) @ e1)))
        th_AS, th_IVC = ang_o("RVOT"), ang_o("IVC"); sgn = 1.0 if (th_IVC - th_AS) % 360 < 180 else -1.0
        sc_ = plan["perimeter_mm"] / L3.NATIVE_P_REF; fr_ = np.cumsum([0.0] + [L3.NATIVE_FRAC[k] for k in L3.NAMES])
        H_k = []
        for ang in angles:
            u_ = ((ang - th_AS) * sgn % 360) / 360; i_ = min(int(np.searchsorted(fr_, u_, side="right")) - 1, 2)
            v_ = (u_ - fr_[i_]) / (fr_[i_ + 1] - fr_[i_]); H_k.append(L3.NATIVE_H_REF[L3.NAMES[i_]] * sc_ * np.sqrt(max(0.0, 1 - (2 * v_ - 1) ** 2)))
        H_k = np.array(H_k); root_rel = np.array([float(P[0, 2] - zring(np.arctan2(P[0, 1], P[0, 0]))) for P in paths])   # root vs local annulus at z_shift 0
        z_shift = float(min(np.min(lowest - c_k), np.min(root_rel - H_k - a.capture))); d_k = depth()
        cap_note_root = (root_rel - z_shift).round(2).tolist()
        cap_note = dict(margin_mm=a.capture, leaflet_height_at_anchor_mm=H_k.round(2).tolist(), root_depth_below_annulus_mm=cap_note_root, AS_deg=round(th_AS, 1), walk=sgn, scale=round(sc_, 4))
        rule = f"CAPTURE: root_k >= H_leaflet(theta_k) + {a.capture:g} below the local annulus (and the default rule)"
        print("capture landing: nominal leaflet height at each anchor (mm): " + ", ".join(f"{v:.1f}" for v in H_k))
        print("capture landing: anchor root depth below the local annulus (mm): " + ", ".join(f"{v:.1f}" for v in cap_note_root))

    planned = (lowest - z_shift).tolist()
    if a.capture is None:
        rule=f"fixed c {a.clearance:g} mm" if a.clearance is not None else  f"rule c_k = {C0:g} + {SLOPE:g} max(d_k,0) ({it} passes)"
    print(f"landing: {rule} -> z_shift {z_shift:+.2f} mm; {z_mid - z_shift:+.2f} mm VENTRICULAR of the widest-band (pilot) landing")
    print("required clearance c_k (mm): " + ", ".join(f"{v:.2f}" for v in c_k))
    print("planned clearance of each anchor below the local annulus (mm): " + ", ".join(f"{v:.2f}" for v in planned))
    C, B, ER, ET, shifts = [], [], [], [], []
    for ang, Cd in zip(angles, paths):
        er_d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang)), 0.0])
        er, et = er_d[0] * e1 + er_d[1] * e2, -er_d[1] * e1 + er_d[0] * e2      # radial / tangential unit vectors in the heart frame
        Cw = place(Cd); Bw = place(np.asarray(ball.vertices) + Cd[-1])
        tp = np.vstack([Cw[:-1] + d * arm_r for d in (er, -er, et, -et, n, -n)] + [Bw])   # arm surface probes + ball surface
        sh = 0.0
        while sd(tp - sh * er).max() > -cfg.START_CLEAR:
            sh += 0.25
            assert sh < 30, f"anchor at {ang:g} deg: no inward shift clears the wall"
        C.append(Cw); B.append(Bw); ER.append(er); ET.append(et); shifts.append(sh)
    shift = max(shifts)
    print(f"anchors: {len(C[0]) - 1} B31 elements each ({cfg.ANCHOR_ELEM * s:.2f} mm), start shift per anchor "
          + ", ".join(f"{v:.2f}" for v in shifts) + f" -> common {shift:.2f} mm inward")

    # ARM vs ROOT elements: an element is ARM (contact with the cuff) when its midpoint lies outside the final cuff radius at its height
    Xf = place(cuff); zc, rc = (Xf - c) @ n, radial(Xf)
    def r_cuff(z):                                                       # final cuff radius at height z (0 beyond its ends)
        sel = np.abs(zc - z) < 0.6
        return rc[sel].max() if sel.any() else 0.0
    # CUFF-CONTACT elements (anchors may not cross the skirt): ARM elements running ALONGSIDE the skirt, at least arm_r + 0.5 mm atrial of the cuff's
    # ventricular rim; where the arm wraps under the rim it is one structure with the frame (contact there = artificial clash with the prescribed cuff)
    z_rim = zc.max() - arm_r - 0.5
    arm_mask, cuff_mask, r_start = [], [], []
    for Cw, er in zip(C, ER):
        Cs = Cw - shift * er; mk, ck = [], []
        for j in range(len(Cw) - 1):
            mid = 0.5 * (Cw[j] + Cw[j + 1]); zm = (mid - c) @ n; rm = radial(mid[None])[0]
            arm = rm > r_cuff(zm) + 0.2; mk.append(arm); ck.append(arm and r_cuff(zm) > 0 and zm < z_rim)
            if arm and r_cuff(zm) > 0:                                   # the expanding cuff could overtake the arm here
                r_start += list(radial(Cs[j:j + 2]) - arm_r)
        arm_mask.append(mk); cuff_mask.append(ck)
    arm_mask, cuff_mask = np.array(arm_mask, bool), np.array(cuff_mask, bool)

    #cuff start crimp : plan crimp, reduced so the crimped skirt starts >= cuff_start_GAP inside every rm and inside the blood pool
    crimp_plan=plan["R0_mm"]/prof [:,0].max()
    crimp_arms=(min(r_start)-cfg.CUFF_START_GAP)/rc.max()
    crimp = min(crimp_plan, crimp_arms)
    while sd(place(cuff, crimp)).max() > 0:
        crimp *= 0.97
        assert crimp > 0.2, "no crimp factor puts the cuff inside the blood pool"
    Xc=place(cuff, crimp)
    print(f"cuff start crimp {crimp:.3f} (plan {crimp_plan:.3f}, inside the anchor arms {crimp_arms:.3f}); start clearance {-sd(Xc).max():.2f} mm; "
          f"radial move {np.linalg.norm(Xf - Xc, axis=1).min():.2f}..{np.linalg.norm(Xf - Xc, axis=1).max():.2f} mm")
    print(f"ARM beam elements {int(arm_mask.sum())} of {arm_mask.size} (the rest = root inside the ventricular cap); "
          f"anchor-cuff contact on {int(cuff_mask.sum())} (alongside the skirt, >= {arm_r + 0.5:.1f} mm from the ventricular rim)")
    for k, (Cw, Bw) in enumerate(zip(C, B)):
        print(f"   anchor {k} ({angles[k]:5.1f} deg): planned clearance {planned[k]:.2f} mm; final arm+ball vs undeformed wall: deepest "
              f"{max(sd(Cw[:-1]).max() + arm_r, sd(Bw).max()):+.2f} mm")
    print(f"final cuff vs undeformed wall: {int((sd(Xf) > 0).sum())} of {len(Xf)} nodes in tissue, deepest {sd(Xf).max():+.2f} mm")

    #write
    d02.write_expander(out/"cuff.vtp", Xc, quads, Xf)
    np.savez(out / "anchors_beam.npz", n=N_ANCHOR, elem=cfg.ANCHOR_ELEM * s, arm_r=arm_r, ball_r=ball_r, ball_faces=np.asarray(ball.faces),
             shift=shift, arm_mask=arm_mask, cuff_mask=cuff_mask, **{f"C{k}": C[k] for k in range(N_ANCHOR)}, **{f"B{k}": B[k] for k in range(N_ANCHOR)},
             **{f"er{k}": ER[k] for k in range(N_ANCHOR)}, **{f"et{k}": ET[k] for k in range(N_ANCHOR)},
             **({"arm_t": float(dev["arm_t"]) * s, "arm_b": float(dev["arm_b"]) * s} if dev is not None and "arm_t" in dev else {}))   # measured arm section (02e 9b) x s
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = e1, e2, n, c - z_shift * n          # device -> heart (final)
    info = dict(id=a.id, device=a.device or "replica STL (frozen stage 0)",size_mm=size, note=note, scale=s, landing="anchor-referenced" if a.capture is None else "capture (native leaflets)",capture=cap_note, clearance_mm=a.clearance, landing_rule=rule, anchor_required_clearance_mm=c_k.tolist(), anchor_depth_undeformed_mm=d_k.tolist(),z_shift_device_mm=z_shift,
                ventricular_of_widest_band_mm=z_mid - z_shift, anchor_planned_clearance_mm=planned, anchor_angles_deg=angles,
                oversizing_pct=100 * (size / plan["d_perim_mm"] - 1), expander_r_widest_mm=float(prof[:, 0].max()), sizing_phase=cfg.SIZING_PHASE,
                axis_rule=a.axis, axis_offset_e1e2_mm=off.tolist(), crimp_cuff=crimp, crimp_cuff_plan=crimp_plan, anchor_start_shift_mm=shift, arm_r_mm=arm_r, ball_r_mm=ball_r,
                n_cuff_nodes=len(Xc), n_beam_elements=int(arm_mask.size), device_to_world=T.tolist(),
                anchor_arm_section_mm=[float(dev["arm_t"]) * s, float(dev["arm_b"]) * s] if dev is not None and "arm_t" in dev else None)
    (out / "device_full.json").write_text(json.dumps(info, indent=1))
    print("wrote", out)

if __name__=="__main__":
    main()


