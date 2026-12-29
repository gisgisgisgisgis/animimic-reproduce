"""A synthetic sequence for rig-controller tests: a 2-segment strip whose elbow bends in the video, plus two joints
that drive no skin. make_strip() -> (seq, true r6d, true t, rig, renderer, video terms)."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animamimic.camera import Camera  # noqa: E402
from animamimic.gltf_rig import MeshData  # noqa: E402
from animamimic.losses import TrackTargets, point_positions  # noqa: E402
from animamimic.merge import VideoTerms, posed  # noqa: E402
from animamimic.render import build_renderer, render_in_chunks  # noqa: E402
from animamimic.rig import Rig, identity_pose, matrix_to_rotation_6d  # noqa: E402
from animamimic.sequence import Sequence  # noqa: E402


def make_strip(names=None):
    """names: joint names of the 4 joints (for grow_from=original)."""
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

    rig.names = names
    vt = VideoTerms(renderer, faces, cam, tr, None, mask, rgb, {"track": 10.0, "depth": 1.0, "mask": 1.0, "rgb": 1.0})
    return seq, r6d, t, rig, renderer, vt
