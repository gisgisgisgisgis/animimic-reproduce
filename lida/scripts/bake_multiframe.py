"""Re-bake a sequence's texture from many video frames, posing the mesh in each frame with a Stage 1 result.

bake_texture.py colours the atlas from frame 0 only, so whatever frame 0 sees edge-on (the front of a face turned
sideways) or not at all comes out smeared or mirrored. Here every chosen frame t is used: the mesh is posed with
the result's vertices for t (normalized coordinates of camera.json), each atlas texel's surface point is projected
into frame t and takes that frame's colour if it is in front in the z-buffer, faces the camera and lies away from
the silhouette and from occlusion edges (the same tests as bake_texture.py). A texel's colour is the weighted mean
over frames, weight ((cos - cos_min) / (1 - cos_min)) ** power (sharp, so the most frontal views dominate and
misregistration between frames blurs less), frame 0 times f0_bonus (the mesh was fitted to it), plus the old
texture with weight prior_weight, which is all that is left where no frame sees the texel.

Uses video frames the scores are computed on, so a run re-baked this way is compared only with runs re-baked the
same way (2026-12-06: prior, UniRig and self-built all re-baked).

  python scripts/bake_multiframe.py --seq data/davis_cows_prior --result outputs/davis_cows_prior/stage1_arap.npz \
      --out data/davis_cows_prior_mf/texture_baked.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animamimic.baked import rasterize  # noqa: E402
from animamimic.camera import Camera  # noqa: E402
from animamimic.gltf_rig import RiggedGLB  # noqa: E402


def atlas_map(uv, faces, T):
    """Atlas texel -> (atlas face, barycentrics) by rasterizing the atlas triangles (texel centres are integers in
    px = (u (T-1), (1-v) (T-1)), the bake's flipped glTF layout). Returns rows, cols, face ids, barycentrics (n, 3)."""
    px = np.stack([uv[:, 0] * (T - 1), (1 - uv[:, 1]) * (T - 1)], 1)
    tri = torch.from_numpy(px[faces]).double()
    fid, bary, _ = rasterize(tri, torch.zeros(len(faces), 3, dtype=torch.float64), T, T)
    fid, bary = fid.numpy(), bary.numpy()
    r, c = np.nonzero(fid >= 0)
    return r, c, fid[r, c], bary[r, c].astype(np.float32)


def vertex_normals(V, F):
    N = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.linalg.norm(N, axis=1, keepdims=True).clip(1e-12)


def frame_weights(seq, t, V, F, P, Nt, cam, cos_min, power, depth_tol=0.005, depth_jump=0.02):
    """Weights (n,) and colours (n, 3) in [0, 1] of the texel surface points P (n, 3) with normals Nt in frame t."""
    frame = np.asarray(Image.open(seq / "frames" / f"{t:05d}.png").convert("RGB"), np.float32) / 255.0
    H = frame.shape[0]
    mask = np.asarray(Image.open(seq / "masks" / f"{t:05d}.png").convert("L").resize((H, H), Image.NEAREST)) > 127
    inner = ndimage.binary_erosion(mask, iterations=max(2, H // 256))
    _, (iy, ix) = ndimage.distance_transform_edt(~inner, return_indices=True)
    frame = frame[iy, ix]  # background replaced by the nearest animal pixel, so bilinear taps never mix it in
    cam.image_size = H
    xy, z = cam.project(torch.from_numpy(V).float())
    _, _, zbuf = rasterize(xy[torch.from_numpy(F.astype(np.int64))] - 0.5, z[torch.from_numpy(F.astype(np.int64))], H, H)
    zb = zbuf.numpy()
    jump = np.zeros_like(mask)
    zf = np.where(np.isfinite(zb), zb, 1e3)
    dy = np.abs(np.diff(zf, axis=0)) > depth_jump
    dx = np.abs(np.diff(zf, axis=1)) > depth_jump
    jump[1:] |= dy
    jump[:-1] |= dy
    jump[:, 1:] |= dx
    jump[:, :-1] |= dx
    edge_px = max(3, H // 160)
    trust = ndimage.binary_erosion(mask, iterations=edge_px) & ~ndimage.binary_dilation(jump, iterations=edge_px)
    pxy, pz = cam.project(torch.from_numpy(P).float())
    p = pxy.numpy().astype(np.float64) - 0.5
    pz = pz.numpy()
    inside = (p >= 0).all(1) & (p <= H - 1.001).all(1)
    x, y = p[:, 0].clip(0, H - 1.001), p[:, 1].clip(0, H - 1.001)
    rx, ry = np.round(x).astype(int), np.round(y).astype(int)
    eye = -(cam.R @ cam.T).numpy()
    view = eye[None] - P
    cos = (Nt * view).sum(1) / np.linalg.norm(view, axis=1)
    ok = inside & (pz <= zb[ry, rx] + depth_tol) & trust[ry, rx]
    w = np.where(ok, ((cos - cos_min) / (1 - cos_min)).clip(0, 1) ** power, 0.0)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    col = ((1 - fx) * (1 - fy) * frame[y0, x0] + fx * (1 - fy) * frame[y0, x0 + 1] +
           (1 - fx) * fy * frame[y0 + 1, x0] + fx * fy * frame[y0 + 1, x0 + 1])
    return w, col


def multiframe(seq, tex, result, frames=None, cos_min=0.2, power=4.0, f0_bonus=2.0, prior_weight=0.02, gutter=3,
               keep=None, f0_from_base=True):
    """tex: (T, T, 3) uint8 atlas laid out by seq/texture_baked.npz, changed in place and returned with stats.
    result: (frames, V, 3) posed vertices of rigged.glb in normalized coordinates. keep: optional (T, T) bool of
    texels to leave as they are. f0_from_base: frame 0's colour is the old texture's (bake_texture.py sampled it
    from frame0.png, up to 1440 px, while frames/ are 512 px; resampling frame 0 here blurred the cows' scores)."""
    seq = Path(seq)
    glb = RiggedGLB(str(seq / "rigged.glb"))
    F = np.asarray(glb.faces, np.int64)
    assert result.shape[1] == len(glb.verts), f"result has {result.shape[1]} vertices, rigged.glb {len(glb.verts)}"
    z = np.load(seq / "texture_baked.npz")
    uv, faces, src = z["uv"], z["faces"], z["src_idx"]
    T = tex.shape[0]
    r, c, fid, b = atlas_map(uv, faces, T)
    if keep is not None:
        sel = ~keep[r, c]
        r, c, fid, b = r[sel], c[sel], fid[sel], b[sel]
    corners = src[faces[fid]]  # (n, 3) glb vertex ids of each texel's triangle
    n_frames = len(result)
    frames = list(range(n_frames)) if frames is None else frames
    cam = Camera.from_json(seq / "camera.json")
    acc = np.zeros((len(r), 3))
    wsum = np.zeros(len(r))
    n_seen = np.zeros(len(r), np.int32)
    seen0 = None
    base = tex[r, c].astype(np.float64) / 255.0
    for t in frames:
        V = result[t].astype(np.float64)
        N = vertex_normals(V, F)
        P = np.einsum("nk,nkd->nd", b, V[corners])
        Nt = np.einsum("nk,nkd->nd", b, N[corners])
        Nt /= np.linalg.norm(Nt, axis=1, keepdims=True).clip(1e-12)
        w, col = frame_weights(seq, t, V, F, P, Nt, cam, cos_min, power)
        if t == 0:
            seen0 = w > 0
            w = w * f0_bonus
            if f0_from_base:
                col = base
        acc += w[:, None] * col
        wsum += w
        n_seen += w > 0
    new = (acc + prior_weight * base) / (wsum + prior_weight)[:, None]
    tex[r, c] = (new * 255).round().clip(0, 255).astype(np.uint8)
    if gutter:  # texels just outside the islands (sampled by bilinear filtering at seams) copy the nearest new texel
        done = np.zeros((T, T), bool)
        done[r, c] = True
        d, (iy, ix) = ndimage.distance_transform_edt(~done, return_indices=True)
        g = (d > 0) & (d <= gutter)
        if keep is not None:
            g &= ~keep
        tex[g] = tex[iy[g], ix[g]]
    stats = {"frames": len(frames), "texels": int(len(r)),
             "seen_frame0": None if seen0 is None else round(float(seen0.mean()), 4),
             "seen_any": round(float((n_seen > 0).mean()), 4), "seen_3plus": round(float((n_seen >= 3).mean()), 4),
             "video_share": round(float((wsum / (wsum + prior_weight)).mean()), 4),
             "cos_min": cos_min, "power": power, "f0_bonus": f0_bonus, "prior_weight": prior_weight,
             "f0_from_base": f0_from_base}
    return tex, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--result", required=True, help="Stage 1 npz with verts (frames, V, 3)")
    ap.add_argument("--out", required=True, help="where to write the new texture_baked.png (stats go next to it)")
    ap.add_argument("--base", default=None, help="texture to start from (default <seq>/texture_baked.png)")
    ap.add_argument("--frames", default=None, help="comma list (default: all)")
    ap.add_argument("--cos_min", type=float, default=0.2)
    ap.add_argument("--power", type=float, default=4.0)
    ap.add_argument("--f0_bonus", type=float, default=2.0)
    ap.add_argument("--prior_weight", type=float, default=0.02)
    ap.add_argument("--f0_resample", action="store_true", help="resample frame 0 from frames/ instead of keeping the "
                                                                 "old texture's frame-0 colours")
    a = ap.parse_args()
    seq = Path(a.seq)
    tex = np.asarray(Image.open(a.base or seq / "texture_baked.png").convert("RGB")).copy()
    verts = np.load(a.result)["verts"]
    frames = [int(x) for x in a.frames.split(",")] if a.frames else None
    tex, stats = multiframe(seq, tex, verts, frames, a.cos_min, a.power, a.f0_bonus, a.prior_weight,
                              f0_from_base=not a.f0_resample)
    out = Path(a.out)
    Image.fromarray(tex).save(out)
    stats["result"] = a.result
    json.dump(stats, open(out.with_name("texture_multiframe.json"), "w"), indent=1)
    print("wrote", out, stats)


if __name__ == "__main__":
    main()
