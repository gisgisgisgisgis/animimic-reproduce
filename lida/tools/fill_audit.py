"""Audit the uniform 109-joint camel rig: what the fill joints hang from, how much skin they got, whether they moved,
and whether they survived the merges."""
import json, sys
from collections import Counter, defaultdict
import numpy as np, torch
sys.path.insert(0, ".")
from animamimic.gltf_rig import RiggedGLB
from animamimic.camera import Camera
from animamimic.legs import split_legs, leg_joints

seq = "data/real_camel_uniform"
glb = RiggedGLB(f"{seq}/rigged.glb")
mesh, rig = glb.mesh(), glb.rig()
names = [glb.g.nodes[n].name or f"joint_{j}" for j, n in enumerate(glb.joint_nodes)]
J, V = rig.num_joints, mesh.verts.shape[0]
kind = ["fill" if n.startswith("fill_") else ("split" if "_s" in n else "orig") for n in names]
children = defaultdict(list)
for j, p in enumerate(rig.parents):
    if p >= 0: children[p].append(j)

W = np.zeros((V, J))
np.add.at(W, (np.repeat(np.arange(V)[:, None], rig.skin_idx.shape[1], 1), rig.skin_idx.numpy()), rig.skin_w.numpy())
# weld UV-seam duplicates so counts are per surface point
key = np.round(mesh.verts.numpy() / 1e-6).astype(np.int64)
_, first = np.unique(key, axis=0, return_index=True)
Wu = W[first]
mass = Wu.sum(0) / len(first) * 100           # % of surface (weighted)
dom = np.bincount(Wu.argmax(1), minlength=J) / len(first) * 100  # % of surface where joint is the largest weight

cam = Camera.from_json(f"{seq}/camera.json", "cpu")
groups = split_legs(mesh.verts, mesh.faces.numpy(), cam)
legset = set(leg_joints(rig, groups))
on_leg = {j: max(W[g][:, j].sum() for g in groups.values()) / max(W[:, j].sum(), 1e-12) for j in range(J)}

motion = {r["joint"]: r for r in json.load(open("outputs/real_camel_uniform/joint_motion.json"))["joints"]}
def survivors(path):
    d = json.load(open(path)); gone = {int(j) for j, _ in d["merge_order"]}; return set(range(J)) - gone
s65 = survivors("outputs/real_camel_merge65/stage1.json")
s43 = survivors("outputs/real_camel_merge43/stage1.json")

out = {}
for k in ("orig", "split", "fill"):
    js = [j for j in range(J) if kind[j] == k]
    out[k] = {"n": len(js), "leaf": sum(1 for j in js if not children[j]),
              "zero_skin(<0.01%)": [names[j] for j in js if mass[j] < 0.01],
              "median_mass_pct": round(float(np.median(mass[js])), 3),
              "rot_max<5deg": sum(1 for j in js if motion[j]["rot_max_deg"] < 5),
              "left_at_65": sum(1 for j in js if j in s65), "left_at_43": sum(1 for j in js if j in s43)}
fills = [j for j in range(J) if kind[j] == "fill"]
par = Counter(names[rig.parents[j]] for j in fills)
out["fill_parents"] = par.most_common()
out["fill_parent_is_leg_joint"] = [(names[j], names[rig.parents[j]]) for j in fills if rig.parents[j] in legset]
out["fill_mostly_on_a_leg(>50%)"] = [(names[j], round(on_leg[j], 2), names[rig.parents[j]]) for j in fills if on_leg[j] > 0.5]
out["fill_with_children"] = [names[j] for j in fills if children[j]]
out["split_on_legs"] = [names[j] for j in range(J) if kind[j] == "split" and j in legset]
out["zero_detail"] = [(names[j], names[rig.parents[j]], [round(float(x), 3) for x in rig.joints[j].tolist()]) for j in range(J) if mass[j] < 0.01]
# how far is each fill from its parent, vs spacing (normalized by longest side)
size = float((mesh.verts.max(0).values - mesh.verts.min(0).values).max())
dist = [float((rig.joints[j] - rig.joints[rig.parents[j]]).norm()) / size for j in fills]
out["fill_to_parent_dist_pct(min/median/max)"] = [round(100 * min(dist), 1), round(100 * float(np.median(dist)), 1), round(100 * max(dist), 1)]
print(json.dumps(out, ensure_ascii=False, indent=1))

# depth of each fill joint below the surface vs the skin it got
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
depth = cKDTree(mesh.verts.numpy()).query(rig.joints.numpy())[0] / size * 100
fd, fm = depth[fills], mass[fills]
zero = fm < 0.01
print("fill depth below surface % (zero-skin / others median):", round(float(np.median(fd[zero])), 1), round(float(np.median(fd[~zero])), 1))
print("spearman(depth, skin mass) over fills:", round(float(spearmanr(fd, fm)[0]), 2))
print("orig+split depth median %:", round(float(np.median(depth[[j for j in range(J) if kind[j] != 'fill']])), 1))
s43f = [names[j] for j in fills if j in s43]
print("fills left at 43:", s43f, "depth", [round(float(depth[j]), 1) for j in fills if j in s43], "mass", [round(float(mass[j]), 2) for j in fills if j in s43])
print("dominant-surface % by kind:", {k: round(float(sum(dom[j] for j in range(J) if kind[j] == k)), 1) for k in ("orig", "split", "fill")})
