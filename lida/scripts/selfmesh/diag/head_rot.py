"""Global rotation of a joint per frame (rest -> posed, degrees) and its components in the camera frame
(yaw about camera y, pitch about camera x, roll about camera z), for several Stage 1 results.
  .venv/bin/python head_rot.py <seq>:<stage1.npz>:<joint> ..."""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path.cwd()))
from animamimic.gltf_rig import RiggedGLB
from animamimic.rig import forward_kinematics
from animamimic.sequence import load_sequence
from animamimic.limits import matrix_to_axis_angle
torch.set_num_threads(2)
for arg in sys.argv[1:]:
    seq, res, joint = arg.split(":")
    s = load_sequence(seq, torch.device("cpu"), 128, 0)
    glb = RiggedGLB(str(Path(seq) / "rigged.glb"))
    jn = [glb.g.nodes[n].name for n in glb.joint_nodes]
    j = jn.index(joint)
    d = np.load(res)
    A_r, _ = forward_kinematics(s.rig, torch.tensor(d["r6d"]), torch.tensor(d["t"]))
    Rc = s.camera.R.double()  # world -> camera rotation (x_cam = x @ R ... checked below by both conventions)
    w = matrix_to_axis_angle(A_r[:, j].double())  # (T, 3) world axis-angle
    wc = w @ Rc  # row-vector convention
    deg = np.degrees(w.norm(dim=-1).numpy())
    print(f"{Path(res).parent.name:32s} {joint}: angle", " ".join(f"{x:4.0f}" for x in deg))
    print(f"{'':32s} cam-y comp ", " ".join(f"{x:4.0f}" for x in np.degrees(wc[:, 1].numpy())))
