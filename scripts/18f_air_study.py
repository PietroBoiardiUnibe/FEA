"""
Device mesh study in air (no heart): the in-heart frame mesh vs a finer literature-level mesh, same device, same crimp/release dynamics
Serves to the purpose of justification of frozen device mesh without a full grid grid independence study.
If the finer mesh changes the device QoIs by less than the tolerance, the in heart mesh is kept; differences are reported as the device-mesh uncertainty..

Usage: python 18f_air_study.py --device evoque_44_ct --meshes frame_hex_h185nl3 frame_hex_h145nl3
Reads : runs/_device/<device>/air_<mesh>/<device>_<mesh>_air_results.npz + _info.json  (03c --air, 05f)
Writes: runs/_device/<device>/air_mesh_study_<mesh A>_vs_<mesh B>.png + .json

Radial force= sum over the 12 plates  of (-RF . e_r) : crimp branch= radial resistive force, release branch= chronic outward force (COF); plotted 
against the plate diameter 2 r_p (r_p = r0 + U . e_r of the plate reference node).
"""
import argparse
import json
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("Agg")
import numpy as np
import fea_config as cfg

LE_START=350.0/54440.0  #transformation start strain sL_S / E_A (Boxwell paper)
TOL=0.05 # 5 %: a mesh difference below this is accepted as negligible for the device QoIs
INK, MUTED, GRID, C1, C2 = "#0b0b0b", "#898781", "#e1e0d9", "#2a78d6", "#eb6834"

def hist(Z,k):
    return Z[k] if k in Z.files else None

def plate_curve(Z):
    """total radial plate force (N) and plate diameter (mm) on the plates' history time axis"""
    lab=Z["labels"]; out_t,F,D=None,0.0,[]
    for n in Z["plate_rp"]:
        x0=Z["X0"][np.searchsorted(lab,n)]; er=np.array([x0[0], x0[1], 0.0]); r0=np.linalg.norm(er);er/=r0
        rf=np.stack([hist(Z, f"hist_n{int(n)}_RF{i}")[:, 1] for i in (1, 2, 3)], 1); u = np.stack([hist(Z, f"hist_n{int(n)}_U{i}")[:, 1] for i in (1, 2, 3)], 1)
        out_t=hist(Z,f"hist_n{int(n)}_RF1")[:,0]; F=F+ (-rf@er); D.append(2*(r0+u@er))
    return out_t, F,np.mean(D,0)

def study(dev,mesh):
    d=cfg.RUNS/"_device" / dev / f"air_{mesh}"; name = f"{dev}_{mesh}_air"
    Z=np.load(d / f"{name}_results.npz"); info = json.loads((d / f"{name}_info.json").read_text()); ph = info["time"]["phases"]
    t,F,D=plate_curve(Z);tc,t1,t2,t3=ph["crimp"][1], ph["release"][0],ph["release"][1],ph["hold"][1]
    q=dict(mesh=mesh, h=info["forcebc"]["mesh_qc"]["h"], across_W=info["forcebc"]["mesh_qc"]["elements_across_width"],NL=info["forcebc"]["mesh_qc"]["NL"],
             hex=info["forcebc"]["n_hex"], nodes=info["forcebc"]["n_frame_nodes"])
    q["D0"] = float(D[0]); q["RRF_peak"] = float(F[t <= tc + 1e-9].max()); q["RRF_crimp_end"] = float(np.interp(t1, t, F)); q["D_crimp"] = float(np.interp(t1, t, D))
    cr,rel=t<=tc+1e-9, (t>=t1)&(t<=t2); D0=q["D0"]
    q["F_crimp_plateau"] = float(F[cr & (D > 0.75 * D0) & (D < 0.90 * D0)].mean())    # crimp branch, before the strut-strut contact spikes
    q["F_release_window"] = float(F[rel & (D > 0.62 * D0) & (D < 0.75 * D0)].mean())  # release branch where the force is well above noise
    q["D_liftoff"] = float(D[rel][F[rel] < 1.0].min())                                 # release: frame leaves the plates (F < 1 N)
    ie,ke,ae=hist(Z,"hist_DFRAME_ALLIE"),hist(Z,"hist_DFRAME_ALLKE"),hist(Z,"hist_DFRAME_ALLAE")
    at = lambda h, x: float(np.interp(x, h[:, 0], h[:, 1]))
    q["AE_IE_crimp_end"] = at(ae, tc) / at(ie, tc); q["AE_growth"] = (at(ae, t3) - at(ae, tc)) / ie[:, 1].max()
    m = ie[:, 1] > 0.05 * ie[:, 1].max(); keI = np.interp(ie[:, 0], ke[:, 0], ke[:, 1]); r = np.where(m, keI / np.maximum(ie[:, 1], 1e-12), 0)
    q["KE_IE_crimp_max"] = float(r[ie[:, 0] <= t1].max()); q["KE_IE_release_max"] = float(r[(ie[:, 0] >= t1) & (ie[:, 0] <= t2)].max()); q["KE_IE_hold_end"] = float(r[-1])
    dt_ = Z["dev_times"]; kc, kh = int(np.argmin(np.abs(dt_ - tc))), int(np.argmin(np.abs(dt_ - t3))); a, b = Z["frame_LEmax"][kc], Z["frame_LEmax"][kh]
    q.update(LE_p99_crimp=float(np.percentile(a, 99)), LE_max_crimp=float(a.max()), transformed=float((a > LE_START).mean()), gt6=float((a > 0.06).mean()), gt8=float((a > 0.08).mean()),
             LE_p99_end=float(np.percentile(b, 99)), LE_max_end=float(b.max()), n_residual_1pct=int((b > 0.01).sum()), Smises_p99_crimp=float(np.percentile(Z["frame_Smises"][kc], 99)))
    q["curve"] = (t, F, D)
    return q

def main():
    ap=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device",default="evoque_44_ct"); ap.add_argument("--meshes",nargs=2,default=["frame_hex_h185nl3", "frame_hex_h145nl3"])
    a=ap.parse_args(); A,B=study(a.device,a.meshes[0]), study(a.device,a.meshes[1])
    keys = [("F_crimp_plateau", "crimp force, mean over 0.75-0.90 D0 (RRF)", "N", 1), ("F_release_window", "release force, mean over 0.62-0.75 D0 (COF)", "N", 1),
            ("D_liftoff", "release: plate diameter at lift-off (F < 1 N)", "mm", 1), ("RRF_peak", "crimp force, peak (strut-contact spikes)", "N", 1), ("LE_p99_crimp", "frame LE p99 at crimp end", "%", 100),
            ("LE_max_crimp", "frame LE max at crimp end", "%", 100), ("transformed", "transformed share at crimp end", "%", 100), ("gt6", "share LE > 6 %", "%", 100),
            ("LE_p99_end", "frame LE p99 after release (recovery)", "%", 100), ("n_residual_1pct", "elements > 1 % after release", "n", 1),
            ("AE_IE_crimp_end", "hourglass ALLAE/IE at crimp end (< 10 %)", "%", 100), ("AE_growth", "ALLAE growth after crimp (% of max IE)", "%", 100),
            ("KE_IE_release_max", "KE/IE max in release (< 5 %)", "%", 100), ("KE_IE_hold_end", "KE/IE at end of hold", "%", 100)]
    tab = []
    for k, lab, u, s in keys:
        va, vb = A[k] * s, B[k] * s; d = (vb - va) / abs(vb) if abs(vb) > 1e-9 else 0.0
        tab.append(dict(qoi=lab, unit=u, in_heart_mesh=va, fine_mesh=vb, rel_diff=d))
    decision_keys = ("F_crimp_plateau", "F_release_window", "D_liftoff", "LE_p99_crimp", "transformed")
    worst = max(abs(r["rel_diff"]) for r, (k, *_) in zip(tab, keys) if k in decision_keys)
    verdict = "KEEP the in-heart mesh (device QoIs within %.0f %%)" % (100 * TOL) if worst < TOL else "FLAG: the finer mesh changes a device QoI by %.1f %% (> %.0f %%): report as U_device" % (100 * worst, 100 * TOL)
    # figure: force-diameter curves + table
    fig = plt.figure(figsize=(15, 8.5), facecolor="white"); g = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25])
    ax = fig.add_subplot(g[0])
    for q, c in ((A, C1), (B, C2)):
        t, F, D = q["curve"]; ax.plot(D, F, color=c, lw=1.6, label=f"{q['mesh']}: h {q['h']} mm, {q['across_W']:.2f} across W, {q['NL']} layers ({q['hex']:,} hex)")
    ax.set_xlabel("plate diameter (mm)"); ax.set_ylabel("total radial force on the 12 plates (N)"); ax.grid(color=GRID); ax.legend(fontsize=8, frameon=False)
    ax.set_title("crimp (RRF, upper branch) and release (COF, lower branch) in air", fontsize=10, loc="left")
    ax2 = fig.add_subplot(g[1]); ax2.axis("off")
    cells = [[r["qoi"], r["unit"], f"{r['in_heart_mesh']:.2f}", f"{r['fine_mesh']:.2f}", f"{100 * r['rel_diff']:+.1f} %"] for r in tab]
    T = ax2.table(cellText=cells, colLabels=["device QoI", "unit", a.meshes[0], a.meshes[1], "fine vs in-heart"], loc="upper center", cellLoc="left", colLoc="left")
    T.auto_set_font_size(False); T.set_fontsize(8); T.scale(1, 1.35)
    ax2.set_title(f"verdict (decision QoIs: crimp plateau force, release-window force, lift-off diameter, LE p99, transformed share): {verdict}", fontsize=9, loc="left", wrap=True)
    fig.suptitle(f"{a.device}: device-mesh study in air (frame only, lam {cfg.CRIMP_LAMBDA_MAX}, crimp {cfg.T_CRIMP} s, release {cfg.T_RAMP} s)", fontsize=12, x=0.02, ha="left")
    out = cfg.RUNS / "_device" / a.device / "mesh_study"; out.mkdir(exist_ok=True)
    stem = f"air_mesh_study_{a.meshes[0]}_vs_{a.meshes[1]}"; fig.savefig(out / f"{stem}.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    (out / f"{stem}.json").write_text(json.dumps(dict(device=a.device, meshes=a.meshes, tolerance=TOL, worst_decision_diff=worst, verdict=verdict, table=tab), indent=1))
    for r in tab:
        print(f"{r['qoi']:<45} {r['unit']:<3} {r['in_heart_mesh']:>10.2f} {r['fine_mesh']:>10.2f} {100 * r['rel_diff']:+7.1f} %")
    print(verdict); print("wrote", out / f"{stem}.png")

if __name__=="__main__":
    main()


