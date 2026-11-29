"""Merge joints of a fitted rig into their parents (the advisor's 2026-11-26 idea: start dense, merge what is not needed).

In this rig's forward kinematics a joint rotates about its own rest position and its children hang from it by
rest offsets. Setting joint j's local rotation to identity and its local translation to zero therefore moves j's
vertices exactly with j's parent, and j's children exactly as if they hung from that parent. So merging j into its
parent is the same as freezing j at the identity, and the cost of merging is how far the surface moves when j is
frozen. No change to the skeleton or the skin is needed during fitting; `merged_rig` builds the smaller rig after.

Costs are measured on the posed surface, in units of the normalized mesh (longest side 1), so 0.005 is 0.5% of
the model's size.
"""
import torch

from .rig import IDENTITY_6D, Rig, forward_kinematics, linear_blend_skinning


@torch.no_grad()
def posed(rig: Rig, verts, r6d, t, frozen):
    r6d, t = r6d.clone(), t.clone()
    r6d[:, frozen] = torch.tensor(IDENTITY_6D, device=r6d.device, dtype=r6d.dtype)
    t[:, frozen] = 0.0
    A_r, A_t = forward_kinematics(rig, r6d, t)
    return linear_blend_skinning(rig, verts, A_r, A_t)


@torch.no_grad()
def merge_costs(rig: Rig, verts, r6d, t, frozen, candidates, quantile=1.0):
    """For every candidate joint: how far the surface moves (max over frames of the vertex-displacement quantile)
    if it is frozen too. frozen: (K,) bool, joints already merged."""
    base = posed(rig, verts, r6d, t, frozen)
    costs = {}
    for j in candidates:
        f = frozen.clone()
        f[j] = True
        d = (posed(rig, verts, r6d, t, f) - base).norm(dim=-1)  # (T, V)
        q = d.max(-1).values if quantile >= 1.0 else torch.quantile(d, quantile, dim=-1)
        costs[j] = float(q.max())
    return costs


@torch.no_grad()
def greedy_merge(rig: Rig, verts, r6d, t, frozen, tol, keep_at_least=1, log=print):
    """Freeze joints one at a time, cheapest first, re-measuring after each, while the cheapest costs less than tol.
    Roots are never merged. Each cost is measured from the current (already merged) surface, so the total drift
    from the unmerged fit can exceed tol; it is reported. Returns the new frozen mask and the merge order."""
    frozen = frozen.clone()
    start = posed(rig, verts, r6d, t, frozen)
    order = []
    while True:
        alive = [j for j, p in enumerate(rig.parents) if p >= 0 and not frozen[j]]
        if int((~frozen).sum()) <= keep_at_least or not alive:
            break
        costs = merge_costs(rig, verts, r6d, t, frozen, alive)
        j = min(costs, key=costs.get)
        if costs[j] >= tol:
            break
        frozen[j] = True
        order.append((j, costs[j]))
    drift = float((posed(rig, verts, r6d, t, frozen) - start).norm(dim=-1).max())
    log(f"merged {len(order)} joints (tol {tol}), {int((~frozen).sum())} left, largest total drift {drift:.4f}")
    return frozen, order, drift


def live_parent(parents, frozen, j):
    """The nearest ancestor of j that is not frozen."""
    p = parents[j]
    while p >= 0 and frozen[p]:
        p = parents[p]
    return p


def merged_rig(rig: Rig, frozen):
    """The smaller rig: frozen joints removed, children re-parented to the nearest live ancestor, skin weights given
    to the nearest live ancestor. Returns the rig and the kept joint indices (new index i = old index keep[i])."""
    frozen = [bool(x) for x in frozen]
    keep = [j for j in range(rig.num_joints) if not frozen[j]]
    new = {old: i for i, old in enumerate(keep)}
    owner = [j if not frozen[j] else live_parent(rig.parents, frozen, j) for j in range(rig.num_joints)]
    parents = [-1 if rig.parents[j] < 0 else new[live_parent(rig.parents, frozen, j)] for j in keep]
    remap = torch.tensor([new[owner[j]] for j in range(rig.num_joints)], device=rig.skin_idx.device)
    return Rig(rig.joints[keep], parents, remap[rig.skin_idx], rig.skin_w), keep
