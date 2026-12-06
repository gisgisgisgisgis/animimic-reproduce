"""Mesh a fitted self-built model (fit_selfmesh.py json) and write it in the sequence's world frame (glTF axes, the
frame camera.json uses): vertices, faces, part tags, skin weights, bones. blender_selfmesh.py --world turns it into
rigged.glb.

The head's mouth and eye parts follow the fitted head, but the lip slit, cavity and tongue keep at least their
designed thickness (they are structure, not something the first frame can measure), so the lips stay separate
surfaces on the meshing grid.

  python scripts/selfmesh/build_fitted.py --species puppy --fit outputs/selfmesh/puppy_fit.json \
      --out outputs/selfmesh/puppy_fitted.npz
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pa import anatomy, sdf  # noqa: E402
from selfmesh import ART, SPECIES, TAGS, Model, seat_eyes, skin_weights  # noqa: E402
from transport import GROUPS, Rig  # noqa: E402

MIN_THICK = {"slit": 0.0016, "cavity": 0.0060, "tongue": 0.0038}


def fitted_model(species, fit):
    model0 = Model(SPECIES[species], ART[species])
    rig = Rig(model0, torch.float64)
    names = rig.names
    J = torch.tensor([fit["joints"][n] for n in names], dtype=torch.float64)
    logs = torch.tensor([fit["log_scales"][g] for g in GROUPS], dtype=torch.float64)
    rig.set_scales(logs)
    J = rig.joints(J)
    m = copy.copy(model0)
    m.J = {n: J[i].numpy().copy() for i, n in enumerate(names)}
    for key in ("body", "carve", "post", "eyes"):
        P = rig.prims(J, key)
        src = rig.lists[key]["prims"]
        ie = ic = 0
        out = []
        for p in src:
            if p.kind == "ellipsoid":
                E = P["E"]
                r = E["r"][ie].numpy().copy()
                if p.tag in MIN_THICK:
                    r[2] = max(r[2], MIN_THICK[p.tag])
                out.append(sdf.ellipsoid(E["c"][ie].numpy(), r, p.bone, p.group, p.k, E["R"][ie].numpy(), p.tag))
                ie += 1
            else:
                C = P["C"]
                out.append(sdf.rcone(C["a"][ic].numpy(), C["b"][ic].numpy(), float(C["ra"][ic]), float(C["rb"][ic]),
                                     p.bone, p.group, p.k, p.tag))
                ic += 1
        setattr(m, key, out)
    # frames used by the skin weights
    Rb, L, _ = rig.bone_frames(J)
    hb = rig.head_b
    Q = (Rb[hb] @ rig.R0[hb].T).numpy()
    m.head_o, m.H = m.J["occiput"], anatomy.basis(m.J["nose"] - m.J["occiput"])
    slit = next(p for p in m.carve if p.tag == "slit")
    m.mouth_c, m.mouth_R = slit.c, slit.R
    m.eye_frames = {s: (m.J["eye" + s],) + tuple(Q @ v for v in model0.eye_frames[s][1:]) for s in "LR"}
    # art in fitted units
    hs = rig.S[GROUPS.index("head")].numpy()
    along = float(L[hb] / rig.L0[hb])
    art = copy.deepcopy(ART[species])
    mo = art["mouth"]
    mo["corner"] *= along
    mo["front"] *= along
    mo["half_width"] *= hs[0]
    mo["half_gap"] = max(mo["half_gap"] * hs[1], MIN_THICK["slit"])
    e = art["eye"]
    se = float(np.sqrt(hs.prod()))
    for k in ("r_eye", "gap", "lid"):
        e[k] *= se
    m.art = art
    if "seat" in e:  # the fitted face moved: seat the eyes again (a small correction of the template's seating)
        seat_eyes(m)
    return m, rig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", default="puppy")
    ap.add_argument("--fit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voxel", type=float, default=0.0011)
    ap.add_argument("--faces", type=int, default=70000)
    ap.add_argument("--camera", help="camera.json the fit used; writes <out>_camera.json for the normalised mesh")
    a = ap.parse_args()
    fit = json.load(open(a.fit))
    m, rig = fitted_model(a.species, fit)
    verts, faces, tags = m.mesh(a.voxel, a.faces)
    names, W = skin_weights(m, verts, faces, tags)
    bn, heads, tails, parents = m.joints_and_bones()
    T = fit["transform"]
    R, t, s = np.array(T["R"]), np.array(T["t"]), T["s"]
    world = lambda X: s * np.asarray(X) @ R.T + t
    np.savez(a.out, verts=world(verts), faces=faces, tags=tags, W=W.astype(np.float32), bone_names=np.array(names),
             bone_heads=world(heads), bone_tails=world(tails), bone_parents=parents, model_verts=verts,
             transform_R=R, transform_t=t, transform_s=s)
    # run_animamimic normalises rigged.glb (bbox centre -> origin, longest side -> 1); the same view of the
    # normalised mesh needs T' = scale * (centre @ R + T)
    if a.camera:
        cam = json.load(open(a.camera))
        Vw = world(verts)
        c = 0.5 * (Vw.min(0) + Vw.max(0))
        sc = 1.0 / np.ptp(Vw, 0).max()
        cam["T"] = (sc * (c @ np.array(cam["R"]) + np.array(cam["T"]))).tolist()
        cam["note"] = f"camera of {a.camera} for the normalised self-built mesh (centre {c.round(4).tolist()}, scale {sc:.5f})"
        json.dump(cam, open(Path(a.out).with_name(Path(a.out).stem + "_camera.json"), "w"), indent=2)
    print(f"{len(verts)} vertices, {len(faces)} faces, {len(names)} bones; world size "
          f"{np.ptp(world(verts), 0).round(3)}; tags", {k: int((tags == v).sum()) for k, v in TAGS.items()})


if __name__ == "__main__":
    main()
