"""03n: NO-ANCHOR DIAGNOSTIC input deck from an existing force-BC run (any law, any heart).
Question: how much does the deployed geometry depend on the anchors being deployed first (EVOQUE sequence)?
The new deck is the frozen run with the anchor model removed and NOTHING else changed (wall, law, supports, frame, nitinol, room skin, plates,
crimp, delivery point DRP = same landing, steps, dt, mass scaling, remaining contact pairs, outputs). The device is then held axially by the
delivery point only.
Reads : runs/<id>/deploy_<level>_<tag>/<name>.inp + <name>_info.json (03c)
Writes: runs/<id>/deploy_<level>_<tag>_noanc/<name>_noanc.inp + <name>_noanc_info.json  (upload both, run as any force-BC job)
Usage : python 03n_noanchor_inp.py --id SYN_0001 --level L3 --tag cen_hard_ramp0.2_fbc_ct_lawHGO
"""
import argparse, json, re
import fea_config as cfg

# anchor item names written by 03c. The left boundary keeps DSKIN_* (room skin) out.
ANC = re.compile(r"(?<![A-Z0-9_])(ANC\d*_[NB]\b|ANC_B\b|BALL\w*|SKIN\d+_\d+|SKINS\d+_\d+|SKIN_(E|N|SURF|MASS|ARM)\b|SKINARM_SURF\b|CPL\d+_\d+)", re.I)


def data_end(lines, i):
    """index of the next keyword line after line i (= end of the data lines of the keyword at i)"""
    j = i + 1
    while j < len(lines) and not lines[j].startswith("*"):
        j += 1
    return j


def cut_anchor_block(L):
    """the anchor model is ONE contiguous block from *NODE,NSET=ANC0_N up to *MATERIAL NITI_EQ: every keyword inside names an anchor item
    (or is the *KINEMATIC line of an anchor coupling). Returns the deck without it + the removed keyword kinds."""
    kw = [i for i, l in enumerate(L) if l.startswith("*") and not l.startswith("**")]
    k0 = next(k for k, i in enumerate(kw) if re.match(r"\*NODE,\s*NSET=ANC0_N", L[i], re.I)); k1 = k0
    while k1 < len(kw) and (ANC.search(L[kw[k1]]) or (L[kw[k1]].upper().startswith("*KINEMATIC") and "CPL" in L[kw[k1 - 1]].upper())):
        k1 += 1
    assert re.match(r"\*MATERIAL", L[kw[k1]], re.I), f"anchor block ends at an unexpected keyword: {L[kw[k1]]}"
    kinds = sorted({re.sub(r"\d+", "#", L[i]) for i in kw[k0:k1]})
    return L[:kw[k0]] + L[kw[k1]:], kinds, kw[k1] - kw[k0]


def drop_references(L, log):
    """anchor references outside the block: ANC_B in VV_PART, step BCs on anchor nodes (22xxxxx), contact inclusions, ANC_B outputs"""
    res, i = [], 0
    while i < len(L):
        l = L[i]; u = l.upper(); j = data_end(L, i)
        if u.startswith("*ELSET") and "ELSET=VV_PART" in u.replace(" ", ""):
            res.append(l)
            for d in L[i + 1:j]:
                res.append(", ".join(t.strip() for t in d.split(",") if t.strip() and t.strip().upper() != "ANC_B")); log["vv_part"] += 1
        elif u.startswith("*BOUNDARY"):
            keep = [d for d in L[i + 1:j] if not re.match(r"\s*22\d{5}\s*,", d)]; log["step_bc_lines"] += (j - i - 1) - len(keep)
            if keep or j == i + 1:                       # a block that only held anchor BCs disappears
                res += [l] + keep
        elif u.startswith("*CONTACT INCLUSIONS"):
            keep = [d for d in L[i + 1:j] if not ANC.search(d)]; log["contact_lines"] += (j - i - 1) - len(keep); res += [l] + keep
        elif (u.startswith("*ELEMENT OUTPUT") or u.startswith("*ENERGY OUTPUT")) and ANC.search(l):
            log["output_blocks"] += 1
        else:
            res += L[i:j]
        i = j
    return res


def drop_invalid_contact_output(L, log):
    """*CONTACT OUTPUT, SURFACE=X is only valid if X is in that step's general-contact domain. Without anchors WALL_INNER is not in the
    step-1 domain (it was there only through the anchor pairs) -> Abaqus pre error; drop such requests (steps without their own
    *CONTACT INCLUSIONS are left unchanged)"""
    steps = []
    for j, l in enumerate(L):
        u = l.upper()
        if u.startswith("*STEP"):
            steps.append(dict(start=j, incl=None))
        elif steps and u.startswith("*CONTACT INCLUSIONS"):
            steps[-1]["incl"] = {t.strip().upper() for d in L[j + 1:data_end(L, j)] for t in d.split(",") if t.strip()}
    drop = set()
    for n, (st, end) in enumerate(zip(steps, [s["start"] for s in steps[1:]] + [len(L)])):
        if st["incl"] is None:
            continue
        for j in range(st["start"], end):
            m = re.match(r"\*CONTACT OUTPUT,\s*SURFACE=(\w+)", L[j], re.I)
            if m and m.group(1).upper() not in st["incl"]:
                drop |= set(range(j, data_end(L, j))); log.setdefault("contact_output_dropped", []).append(f"step {n + 1}: {m.group(1)}")
    return [l for j, l in enumerate(L) if j not in drop]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", default="SYN_0001"); ap.add_argument("--level", default="L3"); ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    src = cfg.RUNS / a.id / f"deploy_{a.level}_{a.tag}"; name = f"{a.id}_{a.level}_{a.tag}"
    info = json.loads((src / f"{name}_info.json").read_text()); L = (src / f"{name}.inp").read_text().splitlines()
    assert "forcebc" in info and info.get("anchors"), "03n needs a force-BC run WITH anchors"
    log = dict(vv_part=0, step_bc_lines=0, contact_lines=0, output_blocks=0)
    out, kinds, nblock = cut_anchor_block(L); out = drop_invalid_contact_output(drop_references(out, log), log)
    left = [l for l in out if ANC.search(l)] + [l for l in out if not l.startswith("*") and re.match(r"\s*2[2-5]\d{5}\s*,", l)]
    assert not left, f"anchor items left in the deck: {left[:5]}"
    dst = src.parent / f"{src.name}_noanc"; dst.mkdir(exist_ok=True); nn = f"{name}_noanc"
    (dst / f"{nn}.inp").write_text("\n".join(out) + "\n")
    fb = dict(info["forcebc"]); fb["pairs_step1"] = [p for p in fb["pairs_step1"] if not ANC.search(p)]; fb["pairs_step2"] = [p for p in fb["pairs_step2"] if not ANC.search(p)]
    info2 = {k: v for k, v in info.items() if k != "anchor_model"}
    info2.update(name=nn, tag=f"{a.tag}_noanc", anchors=None, forcebc=fb,
                 diagnostic=dict(kind="no-anchor (anchors-first dependence)", source_run=name, removed_keywords=kinds, references_removed=log,
                                 unchanged="wall, law, supports, frame, nitinol, room skin, plates, crimp, DRP (U3 + rotations held), steps, dt, mass scaling, outputs",
                                 note="axial position held by the delivery point only; landing check (anchors) not applicable"))
    (dst / f"{nn}_info.json").write_text(json.dumps(info2, indent=1))
    print(f"{name} -> {dst / (nn + '.inp')}\n  lines {len(L)} -> {len(out)} (anchor block {nblock} lines, {len(kinds)} keyword kinds)\n  references removed {log}"
          f"\n  contact step 1 {fb['pairs_step1']}\n  contact step 2 {fb['pairs_step2']}")


if __name__ == "__main__":
    main()