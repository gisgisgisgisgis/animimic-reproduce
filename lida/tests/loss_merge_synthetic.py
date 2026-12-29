"""Run: python tests/loss_merge_synthetic.py (CPU, about a minute).

Synthetic check of the loss merge: a 2-segment strip whose elbow bends in the video, plus two joints that
drive no skin. The video loss should keep the elbow and merge the two skinless joints."""
import math, sys
import torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animamimic.camera import Camera
from animamimic.gltf_rig import MeshData
from animamimic.losses import TrackTargets, point_positions
from animamimic.merge import VideoTerms, frame_video_loss, loss_merge_costs, posed, pick_batch
from animamimic.render import build_renderer, render_in_chunks
from animamimic.rig import Rig, IDENTITY_6D, identity_pose, matrix_to_rotation_6d
from animamimic.sequence import Sequence
from animamimic.stage1 import Stage1Config, run_stage1

torch.manual_seed(0)
dev = torch.device("cpu")
n = 21
xs = torch.linspace(-0.5, 0.5, n)
verts = torch.cat((torch.stack((xs, -0.08 * torch.ones(n), torch.zeros(n)), 1),
                   torch.stack((xs, 0.08 * torch.ones(n), torch.zeros(n)), 1)))
faces = []
for i in range(n - 1):
    faces += [[i, i + 1, n + i], [i + 1, n + i + 1, n + i]]
faces = torch.tensor(faces)
V = verts.shape[0]
mesh = MeshData(verts, faces, torch.rand(V, 2), torch.rand(8, 8, 3))
# joints: 0 root (-0.5), 1 elbow (0), 2 skinless (0.25, child of 1), 3 skinless leaf (0.45, child of 2)
joints = torch.tensor([[-0.5, 0, 0], [0.0, 0, 0], [0.25, 0, 0], [0.45, 0, 0]])
right = (verts[:, 0] > 0).long()
rig = Rig(joints, [-1, 0, 1, 2], right[:, None], torch.ones(V, 1))
cam = Camera.look_at(2.0, 0.0, 0.0, 40.0, 64)

T = 8
r6d, t = identity_pose(T, 4, dev)
for f in range(T):
    a = 0.8 * f / (T - 1)
    R = torch.tensor([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    r6d[f, 1] = matrix_to_rotation_6d(R[None])[0]
target = posed(rig, verts, r6d, t, torch.zeros(4, dtype=torch.bool))
renderer = build_renderer(mesh, cam, dev, "raster", 1e-4)
rgb, mask = render_in_chunks(renderer, target)
face = torch.arange(len(faces))
bary = torch.full((len(faces), 3), 1 / 3)
xy, z = cam.project(point_positions(target, faces, face, bary))
tr = TrackTargets(face, bary, xy, torch.ones(T, len(faces), dtype=torch.bool), None, 0)
seq = Sequence(mesh, rig, cam, rgb, mask, tr)

# costs at the true pose: the elbow is expensive, the skinless joints free
vt = VideoTerms(renderer, faces, cam, tr, None, mask, rgb, {"track": 10.0, "depth": 1.0, "mask": 1.0, "rgb": 1.0})
base = frame_video_loss(target, vt)
costs = loss_merge_costs(rig, verts, r6d, t, torch.zeros(4, dtype=torch.bool), [1, 2, 3], vt, base, 2)
print("costs at the true pose", {k: round(v, 5) for k, v in costs.items()})
assert costs[1] > 0.01 and costs[2] < 1e-6 and costs[3] < 1e-6
assert pick_batch(costs, rig.parents, 1e-3, 5) == [2]  # 3 is 2's child, so not in the same round

cfg = Stage1Config(iters=400, lr=0.01, batch_frames=4, merge_at=150, merge_by="loss", merge_refit=30,
                   merge_eps=0.05, merge_batch=0.5, w_smooth=0.0)
res = run_stage1(seq, cfg, dev, "raster", log_every=100)
print("frozen", res["frozen"].tolist(), "rounds", [(r["iter"], r["joints"]) for r in res["merge_rounds"]],
      "iters_run", res["iters_run"])
assert res["frozen"].tolist() == [False, False, True, True], res["frozen"]
assert res["iters_run"] >= 400
print("OK")
