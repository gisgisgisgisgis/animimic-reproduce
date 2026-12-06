"""After bake_texture.py: give the self-built mesh's inner parts their own colours and fill unbaked holes.

Frame 0 cannot show the inside of the mouth, the tongue, the eyeballs under the lids or the inside of the lids, but
the mesh knows which vertices they are (tags from selfmesh.py). Atlas triangles whose vertices are mostly such a part
are painted with that part's colour (eyes: iris and pupil facing out, sclera elsewhere). Atlas texels the bake left
pure white (not seen, not mirrored, not diffused) take the colour of the nearest baked texel.

  python scripts/selfmesh/recolor_selfmesh.py --seq data/paper_dog_selfmesh --npz outputs/selfmesh/puppy_fitted.npz
Keeps the bake's own result as texture_baked_raw.png.
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from animamimic.gltf_rig import RiggedGLB  # noqa: E402

PALETTE = {1: (110, 28, 32), 2: (219, 115, 122), 3: (204, 194, 179), 4: (51, 28, 15), 5: (8, 5, 5), 6: (45, 30, 26),
           7: (18, 15, 15), 8: (40, 28, 26)}


def texels(q, T):
    """Texels covered by an atlas triangle with texel corners q (3, 2): (rows, cols, barycentric weights (n, 3)),
    with half a texel of slack so neighbouring triangles leave no gaps."""
    x0, y0 = np.floor(q.min(0) - 1).astype(int).clip(0, T - 1)
    x1, y1 = np.ceil(q.max(0) + 1).astype(int).clip(0, T - 1)
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
    p = np.stack([xs.ravel(), ys.ravel()], 1).astype(float)
    A = np.array([[q[0, 0] - q[2, 0], q[1, 0] - q[2, 0]], [q[0, 1] - q[2, 1], q[1, 1] - q[2, 1]]])
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    l12 = np.linalg.solve(A, (p - q[2]).T).T
    bary = np.concatenate([l12, 1 - l12.sum(1, keepdims=True)], 1)
    inside = (bary > -0.6 / max(np.ptp(q[:, 0]), np.ptp(q[:, 1]), 1)).all(1)
    if not inside.any():
        return None
    b = bary[inside].clip(0, 1)
    return p[inside, 1].astype(int), p[inside, 0].astype(int), b / b.sum(1, keepdims=True)


def paint_eyes(tex, faces, px, src, X, tags, eye, pal, soft_deg=1.5):
    """Paint the eyeball triangles texel by texel: pupil within pupil_deg of the eye's outward axis, iris within
    iris_deg, sclera elsewhere, with a soft edge of soft_deg (round discs, not the triangles' jagged outline).
    faces/px: atlas faces and texel positions of the atlas vertices; src: atlas vertex -> mesh vertex; X, tags: mesh
    vertex positions and part tags."""
    eyev = np.nonzero(np.isin(tags, (3, 4, 5)))[0]
    P = X[eyev]
    a0 = P[np.argmax(np.linalg.norm(P - P.mean(0), axis=1))]  # split the two eyeballs: nearer to a0 or not
    side = np.linalg.norm(P - a0, axis=1) < np.linalg.norm(P - P[np.argmax(np.linalg.norm(P - a0, axis=1))], axis=1)
    axes = []
    for s in (side, ~side):
        ids = eyev[s]
        c = X[ids].mean(0)
        pup = ids[tags[ids] == 5]
        n = X[pup].mean(0) - c
        axes.append((c, n / np.linalg.norm(n)))
    col = {k: np.array(pal[k], float) for k in (3, 4, 5)}
    for f in faces:
        Q = X[src[f]]
        c, n = min(axes, key=lambda cn: np.linalg.norm(Q.mean(0) - cn[0]))
        hit = texels(px[f], tex.shape[0])
        if hit is None:
            continue
        r, cc, b = hit
        u = b @ Q - c
        ang = np.degrees(np.arccos(((u @ n) / np.linalg.norm(u, axis=1)).clip(-1, 1)))
        w_p = np.clip((eye["pupil_deg"] + soft_deg - ang) / (2 * soft_deg), 0, 1)
        w_i = np.clip((eye["iris_deg"] + soft_deg - ang) / (2 * soft_deg), 0, 1)
        rgb = w_p[:, None] * col[5] + (w_i - w_p)[:, None] * col[4] + (1 - w_i)[:, None] * col[3]
        tex[r, cc] = rgb.round().astype(np.uint8)


def blend_parts(tex, faces, px, vtags, blend, pal):
    """Parts painted as a smooth blend over the baked colour (lid rims, lip lines): in each triangle touching such a
    part, the part's weight at a texel is the barycentric sum of its corners that belong to it, so the colour fades
    out over one triangle instead of ending in the triangles' jagged outline."""
    n = 0
    for f in faces:
        t3 = vtags[f]
        for t in blend:
            on = (t3 == t).astype(float)
            if not on.any():
                continue
            hit = texels(px[f], tex.shape[0])
            if hit is None:
                continue
            r, cc, b = hit
            w = (b @ on)[:, None]
            tex[r, cc] = ((1 - w) * tex[r, cc] + w * np.array(pal[t], float)).round().astype(np.uint8)
            n += 1
    return n


def frame0_seen(seq, Vn, F, cos_min=0.25, depth_tol=0.005, depth_jump=0.02):
    """Which mesh vertices frame 0 shows (z-buffer, facing the camera at more than cos_min, away from the silhouette
    and from occlusion edges: the same tests as bake_texture.py) and the frame with its background filled.
    Vn: vertices in the normalized coordinates of camera.json; F: faces. Returns (seen (V,), xy (V, 2), frame)."""
    import torch
    from animamimic.baked import rasterize
    from animamimic.camera import Camera
    frame = np.asarray(Image.open(seq / "frame0.png").convert("RGB"), np.float32) / 255.0
    H = frame.shape[0]
    mask = np.asarray(Image.open(seq / "frame0_mask.png").convert("L").resize((H, H), Image.NEAREST)) > 127
    inner = ndimage.binary_erosion(mask, iterations=max(2, H // 256))
    _, (iy, ix) = ndimage.distance_transform_edt(~inner, return_indices=True)
    frame = frame[iy, ix]
    cam = Camera.from_json(seq / "camera.json")
    cam.image_size = H
    V = torch.from_numpy(Vn).float()
    xy, z = cam.project(V)
    Ft = torch.from_numpy(F.astype(np.int64))
    _, _, zbuf = rasterize(xy[Ft] - 0.5, z[Ft], H, H)
    zb = zbuf.numpy()
    jump = np.zeros_like(mask)
    for axis in (0, 1):
        dd = np.abs(np.diff(np.where(np.isfinite(zb), zb, 1e3), axis=axis)) > depth_jump
        if axis == 0:
            jump[1:] |= dd
            jump[:-1] |= dd
        else:
            jump[:, 1:] |= dd
            jump[:, :-1] |= dd
    edge_px = max(3, H // 160)
    trust = ndimage.binary_erosion(mask, iterations=edge_px) & ~ndimage.binary_dilation(jump, iterations=edge_px)
    N = np.zeros_like(Vn)
    fn = np.cross(Vn[F[:, 1]] - Vn[F[:, 0]], Vn[F[:, 2]] - Vn[F[:, 0]])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True).clip(1e-12)
    eye = -(cam.R @ cam.T).numpy()
    view = eye[None] - Vn
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    cos = (N * view).sum(1)
    p = xy.numpy() - 0.5
    inside = (p >= 0).all(1) & (p <= H - 1).all(1)
    rx, ry = np.clip(np.round(p[:, 0]).astype(int), 0, H - 1), np.clip(np.round(p[:, 1]).astype(int), 0, H - 1)
    seen = inside & (z.numpy() <= zb[ry, rx] + depth_tol) & (cos > cos_min) & trust[ry, rx]
    return seen, p, frame


def mirror_fill(tex, faces, px, src, near, d, glb, seq, max_pair=0.003):
    """Fill what frame 0 does not show from the mirror image of the mesh's other side. The self-built model is exactly
    left-right symmetric in its own frame (y is lateral) up to the fitted frame-0 pose, so each vertex's partner is the
    vertex nearest its mirror image there, accepted only within max_pair (model units) of it. The head is mirrored
    across its own midplane (halfway between the eyes, normal along eyeL - eyeR from the lid joints), since a turned
    head is not symmetric about y = 0; the rest across y = 0, where asymmetric legs find no partner and keep the bake.
    This needs no symmetry-plane search, which on the puppy matched only 22 % of the hidden texels and left the far
    side of the face a grey smear. A texel's colour becomes w * baked + (1 - w) * frame-0 colour at the
    mirror point, w = barycentric share of its corners frame 0 shows, wherever all three partners are shown.
    faces/px/src: atlas faces, texel positions, atlas vertex -> glb vertex; near: glb vertex -> model vertex.
    Returns how many texels changed."""
    Vn = glb._normalize(np.asarray(glb.verts, np.float64))
    seen, p, frame = frame0_seen(seq, Vn, np.asarray(glb.faces))
    M = np.asarray(d["model_verts"], np.float64)
    names = [str(x) for x in d["bone_names"]]
    R, t, s = d["transform_R"], d["transform_t"], float(d["transform_s"])
    heads_m = (d["bone_heads"] - t) @ R / s  # world = s * X @ R.T + t
    eL = 0.5 * (heads_m[names.index("lidUL")] + heads_m[names.index("lidDL")])
    eR = 0.5 * (heads_m[names.index("lidUR")] + heads_m[names.index("lidDR")])
    n_h = (eL - eR) / np.linalg.norm(eL - eR)
    c_h = 0.5 * (eL + eR)
    head = d["W"][:, [names.index(k) for k in ("head", "jaw", "lidUL", "lidDL", "lidUR", "lidDR")]].sum(1) >= 0.5
    Mm = M * np.array([1.0, -1.0, 1.0])
    Mm[head] = M[head] - 2 * ((M[head] - c_h) @ n_h)[:, None] * n_h[None]
    dist, part = cKDTree(M).query(Mm)
    g_of = np.full(len(M), -1)
    g_of[near] = np.arange(len(near))
    partner = np.where(dist[near] < max_pair, g_of[part[near]], -1)  # glb vertex -> its mirror partner's glb vertex
    H = frame.shape[0]
    T = tex.shape[0]
    n = 0
    for f in faces:
        g3 = src[f]
        s3 = seen[g3]
        if s3.all():
            continue
        p3 = partner[g3]
        if (p3 < 0).any() or not seen[p3].all():
            continue
        hit = texels(px[f], T)
        if hit is None:
            continue
        r, c, b = hit
        w = (b @ s3.astype(float))[:, None]
        q = b @ p[p3]  # frame-0 pixel of the mirror point (projection is near-linear across one small triangle)
        x, y = q[:, 0].clip(0, H - 1.001), q[:, 1].clip(0, H - 1.001)
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = (x - x0)[:, None], (y - y0)[:, None]
        col = ((1 - fx) * (1 - fy) * frame[y0, x0] + fx * (1 - fy) * frame[y0, x0 + 1] +
               (1 - fx) * fy * frame[y0 + 1, x0] + fx * fy * frame[y0 + 1, x0 + 1]) * 255.0
        tex[r, c] = (w * tex[r, c] + (1 - w) * col).round().clip(0, 255).astype(np.uint8)
        n += len(r)
    print(f"mirror fill: frame 0 shows {seen.mean():.1%} of the vertices, {(partner >= 0).mean():.1%} have a mirror "
          f"partner (head: {(partner[head[near]] >= 0).mean():.1%}, head plane {np.degrees(np.arccos(abs(n_h[1]))):.1f} "
          f"deg off y); {n} texels refilled")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--species", default="", help="use species_self.ART[species] palette and eye angles")
    ap.add_argument("--white", type=int, default=236, help="texels brighter than this in all channels are holes")
    ap.add_argument("--no_mirror", action="store_true", help="skip the exact left-right mirror fill (mirror_fill)")
    ap.add_argument("--result", default=None, help="Stage 1 npz: after the mirror fill, re-bake from all its frames "
                                                   "(scripts/bake_multiframe.py), before the parts are painted")
    ap.add_argument("--mf_power", type=float, default=4.0, help="bake_multiframe.py --power")
    ap.add_argument("--mf_f0_bonus", type=float, default=2.0, help="bake_multiframe.py --f0_bonus")
    a = ap.parse_args()
    seq = Path(a.seq)
    glb = RiggedGLB(str(seq / "rigged.glb"))
    d = np.load(a.npz)
    dist, near = cKDTree(d["verts"]).query(glb.verts)
    assert dist.max() < 1e-4, f"rigged.glb does not match {a.npz} (max distance {dist.max():.2e})"
    tags = d["tags"][near]
    z = np.load(seq / "texture_baked.npz")
    uv, faces, src = z["uv"], z["faces"], z["src_idx"]
    raw = seq / "texture_baked_raw.png"
    if not raw.exists():
        shutil.copy(seq / "texture_baked.png", raw)
    img = Image.open(raw).convert("RGB")
    T = img.width
    px = np.stack([uv[:, 0] * (T - 1), (1 - uv[:, 1]) * (T - 1)], 1)  # the bake stores the atlas flipped (glTF)
    cover = Image.new("L", (T, T), 0)
    dc = ImageDraw.Draw(cover)
    for f in faces:
        dc.polygon([tuple(px[i]) for i in f], fill=255)
    tex = np.asarray(img).copy()
    covered = np.asarray(cover) > 0
    hole = covered & (tex.min(-1) > a.white)
    if hole.any():
        _, (iy, ix) = ndimage.distance_transform_edt(hole | ~covered, return_indices=True)
        tex[hole] = tex[iy[hole], ix[hole]]
    if not a.no_mirror and "model_verts" in d.files:
        mirror_fill(tex, faces, px, src, near, d, glb, seq)
    if a.result:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from bake_multiframe import multiframe
        tex, st = multiframe(seq, tex, np.load(a.result)["verts"], power=a.mf_power, f0_bonus=a.mf_f0_bonus)
        print("multi-frame bake:", st)
    out = Image.fromarray(tex)
    dr = ImageDraw.Draw(out)
    ft = tags[src[faces]]
    pal = dict(PALETTE)
    eye = {}
    if a.species:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from species_self import ART as ART_
        pal.update(ART_[a.species].get("palette", {}))
        eye = ART_[a.species]["eye"]
    blend = tuple(ART_[a.species].get("blend_tags", ())) if a.species else ()
    n_painted = {}
    eye_faces = []
    for k, (f, t3) in enumerate(zip(faces, ft)):
        vals, cnt = np.unique(t3, return_counts=True)
        t = int(vals[cnt.argmax()])
        if t in (3, 4, 5) and "iris_deg" in eye:
            eye_faces.append(k)
        elif t not in blend and pal.get(t) is not None and cnt.max() >= 2:
            dr.polygon([tuple(px[i]) for i in f], fill=pal[t])
            n_painted[t] = n_painted.get(t, 0) + 1
    tex = np.asarray(out).copy()
    if eye_faces:
        paint_eyes(tex, faces[eye_faces], px, src, np.asarray(glb.verts, float), tags, eye, pal)
        n_painted["eye (per texel)"] = len(eye_faces)
    if blend:
        n_painted[f"blended {blend}"] = blend_parts(tex, faces, px, tags[src], blend, pal)
    Image.fromarray(tex).save(seq / "texture_baked.png")
    print(f"filled {int(hole.sum())} white texels ({hole.sum() / covered.sum():.2%} of the atlas); painted faces by part:",
          n_painted)


if __name__ == "__main__":
    main()
