"""Rig controllers: during Stage 1, decide which joints of the (dense) rig are live.

A frozen joint is held at the identity, which is exactly the same as merging it into its parent (animamimic/merge.py).
So cutting a joint is freezing it, and growing one back is unfreezing it: the dense rig from densify_skeleton.py is the
pool of every joint that could exist, and a controller moves joints in and out of the live set while the fit runs.

Stage 1 calls `ctl.before_iter(it, fit)` at every iteration; a controller changes fit.frozen, fit.end (the last
iteration), and may reset the optimizer through fit. Pick one with Stage1Config.merge_by:

  none     every joint stays live.
  motion   at merge_at, merge joints one at a time by how far the surface moves (greedy_merge), down to merge_to.
  loss     from merge_at, rounds that cut the joints whose freezing raises the video loss least (quick screen), with a
           refit between rounds and a rollback when the refitted loss rises too much.
  growcut  start from a few joints (grow_from), then in rounds: cut live joints the video does not need (as `loss`),
           and grow back the frozen joints the video pulls on hardest (gradient of the video loss at the identity),
           cut joints included. Ends when a round changes nothing, when the loss stops improving, or after grow_rounds.

To try a new rule: subclass RigController, register it in CONTROLLERS, and add its settings to Stage1Config.
"""
import torch

from .merge import frame_video_loss, greedy_merge, joint_gradients, local_merge_costs, loss_merge_costs, pick_batch, posed


class Fit:
    """What a controller may read and change during Stage 1."""

    def __init__(self, rig, rest, r6d, t, frozen, identity, cfg, vt, make_opt, log):
        self.rig, self.rest, self.r6d, self.t, self.frozen = rig, rest, r6d, t, frozen
        self.identity, self.cfg, self.vt, self.make_opt, self.log = identity, cfg, vt, make_opt, log
        self.opt = make_opt()
        self.end = cfg.iters

    @property
    def live(self):
        return int((~self.frozen).sum())

    def non_root(self, live=True):
        return [j for j, p in enumerate(self.rig.parents) if p >= 0 and bool(self.frozen[j]) != live]

    def hold_frozen(self):
        with torch.no_grad():
            self.r6d[:, self.frozen] = self.identity
            self.t[:, self.frozen] = 0.0

    def set_frozen(self, frozen):
        self.frozen = frozen
        self.hold_frozen()

    def reset_momentum(self, joints):
        """Zero Adam's first moment of these joints (frozen joints still collect gradients, so a joint that comes back
        to life would otherwise start with a stale push). The second moment and step count stay."""
        for p in (self.r6d, self.t):
            st = self.opt.state.get(p)
            if st and "exp_avg" in st:
                st["exp_avg"][:, joints] = 0.0

    def video_loss(self):
        return frame_video_loss(posed(self.rig, self.rest, self.r6d, self.t, self.frozen), self.vt)


class RigController:
    needs_video = False  # True: Stage 1 builds fit.vt (per-frame video loss)

    def __init__(self, cfg):
        self.cfg = cfg
        self.order, self.rounds, self.drift, self.ref_loss = [], [], None, None

    def setup(self, fit):
        pass

    def before_iter(self, it, fit):
        pass

    def report(self):
        return {"merge_order": [(int(j), c) for j, c in self.order], "merge_drift": self.drift,
                "merge_rounds": self.rounds, "merge_ref_loss": self.ref_loss}


class NoMerge(RigController):
    pass


class MotionMerge(RigController):
    def before_iter(self, it, fit):
        cfg = self.cfg
        if it != cfg.merge_at:
            return
        frozen, self.order, self.drift = greedy_merge(
            fit.rig, fit.rest, fit.r6d.detach(), fit.t.detach(), fit.frozen,
            cfg.merge_tol if cfg.merge_tol > 0 else float("inf"), keep_at_least=max(cfg.merge_to, 1), log=fit.log)
        fit.set_frozen(frozen)


class LossMerge(RigController):
    """Rounds of cutting by the rise of the video loss; see Stage1Config.merge_by."""
    needs_video = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.active, self.next, self.snapshot = cfg.merge_at >= 0, cfg.merge_at, None

    def tau(self):
        if self.cfg.merge_cost == "local":
            return self.cfg.merge_eps_local
        if self.cfg.merge_cost != "global":
            raise ValueError(f"merge_cost {self.cfg.merge_cost!r}: global or local")
        return self.cfg.merge_eps * self.ref_loss

    def before_iter(self, it, fit):
        if not self.active or it != self.next:
            return
        cfg = self.cfg
        base = fit.video_loss()
        stop = None
        if self.ref_loss is None:
            self.ref_loss = float(base.mean())
            fit.log(f"loss merge: reference video loss {self.ref_loss:.5f} per frame at iter {it}, "
                    f"tau {self.tau():.6f} ({cfg.merge_cost} cost)")
        if self.snapshot is not None:
            self.rounds[-1]["loss_after_refit"] = float(base.mean())
            if float(base.mean()) > (1 + cfg.merge_eps_total) * self.ref_loss:
                with torch.no_grad():
                    fit.r6d.copy_(self.snapshot[0])
                    fit.t.copy_(self.snapshot[1])
                fit.frozen = self.snapshot[2]
                self.order = self.order[:len(self.order) - len(self.rounds[-1]["joints"])]
                self.rounds[-1]["rolled_back"] = True
                fit.opt = fit.make_opt()
                stop = f"rolled back the last round (video loss {float(base.mean()):.5f} > " \
                       f"{1 + cfg.merge_eps_total:.3f} x reference)"
        if stop is None:
            alive = fit.non_root(live=True)
            if fit.live <= max(cfg.merge_to, 1) or not alive:
                stop = "joint floor reached"
            else:
                if cfg.merge_cost == "local":
                    costs = local_merge_costs(fit.rig, fit.rest, fit.r6d.detach(), fit.t.detach(), fit.frozen, alive,
                                              fit.vt, cfg.merge_topk)
                else:
                    costs = loss_merge_costs(fit.rig, fit.rest, fit.r6d.detach(), fit.t.detach(), fit.frozen, alive,
                                             fit.vt, base, cfg.merge_topk)
                room = fit.live - max(cfg.merge_to, 1)
                batch = pick_batch(costs, fit.rig.parents, self.tau(),
                                   min(room, max(1, int(cfg.merge_batch * len(alive)))))
                cheapest = min(costs.values())
                if not batch:
                    stop = f"cheapest merge costs {cheapest:.6f} >= tau"
                else:
                    self.snapshot = (fit.r6d.detach().clone(), fit.t.detach().clone(), fit.frozen.clone())
                    frozen = fit.frozen.clone()
                    frozen[batch] = True
                    fit.set_frozen(frozen)
                    self.order += [(j, costs[j]) for j in batch]
                    self.rounds.append({"iter": it, "joints": batch, "costs": [costs[j] for j in batch],
                                        "loss_before": float(base.mean()), "cheapest": cheapest, "left": fit.live})
                    fit.log(f"loss merge round {len(self.rounds)} at iter {it}: merged {len(batch)} joints, "
                            f"{fit.live} left, costs {min(costs[j] for j in batch):.6f}-"
                            f"{max(costs[j] for j in batch):.6f}")
                    self.next = it + cfg.merge_refit
        if stop is not None:
            self.active = False
            fit.end = it + (cfg.iters - cfg.merge_at)
            fit.log(f"loss merge stopped at iter {it}: {stop}; {fit.live} joints left, fitting to iter {fit.end}")


def initial_live(rig, grow_from):
    """Joints live at the start of a growcut fit. original: the joints of the rig before densify_skeleton.py (names
    without _s<i> and fill_ parts); all: every joint; roots: only the roots."""
    K = rig.num_joints
    if grow_from == "all":
        return torch.ones(K, dtype=torch.bool)
    if grow_from == "roots":
        return torch.tensor([p < 0 for p in rig.parents])
    if grow_from == "original":
        if rig.names is None:
            raise ValueError("grow_from=original needs joint names (load the rig from a glb)")
        import re
        return torch.tensor([not (n.startswith("fill_") or re.search(r"_s\d+$", n)) for n in rig.names])
    raise ValueError(f"grow_from {grow_from!r}: original, all or roots")


class GrowCut(RigController):
    """Cut what the video does not need, grow back what it pulls on; see the module docstring.

    Round at iteration `next` (from merge_at, then every merge_refit):
      1. per-frame video loss L of the current fit; L_best = the lowest round loss so far. (No rollback as in `loss`:
         the fit's own noise moves L by more than a cheap cut does, and a cut the video needed is grown back in a
         later round, since a frozen joint the video pulls on has a large gradient.)
      2. cut: live non-root joints whose freezing raises the video loss by less than merge_eps x L_best (top-k frame
         mean), at most merge_batch of the live joints, never a joint with its parent, not the ones grown last round.
      3. grow: the grow_batch x live frozen joints with the largest video-loss gradient, if it is at least grow_tau x
         the largest gradient among live joints; not the joints cut in this round.
      4. refit merge_refit iterations.
    Stops after grow_rounds rounds, or when a round neither cuts nor grows, or when the loss has not improved by
    merge_eps in `grow_patience` rounds; then fits iters - merge_at more iterations.
    """
    needs_video = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.next, self.active = max(cfg.merge_at, 0), True
        self.best, self.since_best, self.last = None, 0, None

    def setup(self, fit):
        live = initial_live(fit.rig, self.cfg.grow_from).to(fit.frozen.device)
        fit.set_frozen(~live)
        fit.end = max(fit.end, self.next + self.cfg.grow_rounds * self.cfg.merge_refit + 1)  # room for every round
        fit.log(f"growcut: {fit.live} of {fit.rig.num_joints} joints live at the start ({self.cfg.grow_from})")

    def before_iter(self, it, fit):
        if not self.active or it != self.next:
            return
        cfg = self.cfg
        base = fit.video_loss()
        L = float(base.mean())
        if self.ref_loss is None:
            self.ref_loss = L
        row = {"iter": it, "loss": L, "live_before": fit.live}
        if self.best is None or L < self.best * (1 - cfg.merge_eps):
            self.best, self.since_best = L, 0
        else:
            self.since_best += 1
            self.best = min(self.best, L)

        grown_last = set(self.last["grown"]) if self.last else set()
        alive = [j for j in fit.non_root(live=True) if j not in grown_last]
        cut = []
        if alive:
            costs = loss_merge_costs(fit.rig, fit.rest, fit.r6d.detach(), fit.t.detach(), fit.frozen, alive, fit.vt,
                                     base, cfg.merge_topk)
            room = fit.live - max(cfg.merge_to, 1)
            cut = pick_batch(costs, fit.rig.parents, cfg.merge_eps * self.best,
                             min(room, max(1, int(cfg.merge_batch * len(alive))))) if room > 0 else []
            row["cut_costs"] = [costs[j] for j in cut]
            self.order += [(j, costs[j]) for j in cut]
        frozen = fit.frozen.clone()
        frozen[cut] = True
        fit.set_frozen(frozen)

        grow = []
        cand = [j for j in fit.non_root(live=False) if j not in cut]
        if cand:
            g = joint_gradients(fit.rig, fit.rest, fit.r6d.detach(), fit.t.detach(), fit.frozen, fit.vt)
            live_g = [float(g[j]) for j in fit.non_root(live=True)]
            floor = cfg.grow_tau * (max(live_g) if live_g else 0.0)
            n = max(1, int(cfg.grow_batch * fit.live))
            ranked = sorted(cand, key=lambda j: -float(g[j]))
            grow = [j for j in ranked[:n] if float(g[j]) > floor and float(g[j]) > 0]
            row["grow_grads"] = [float(g[j]) for j in grow]
        frozen = fit.frozen.clone()
        frozen[grow] = False
        fit.set_frozen(frozen)
        if grow:
            fit.reset_momentum(grow)

        row.update(cut=cut, grown=grow, live_after=fit.live)
        self.rounds.append(row)
        self.last = row
        fit.log(f"growcut round {len(self.rounds)} at iter {it}: loss {L:.5f} (best {self.best:.5f}), cut {len(cut)}, "
                f"grew {len(grow)}, {fit.live} live")
        stop = None
        if len(self.rounds) >= cfg.grow_rounds:
            stop = f"{cfg.grow_rounds} rounds"
        elif not cut and not grow:
            stop = "a round changed nothing"
        elif self.since_best >= cfg.grow_patience:
            stop = f"no improvement by {cfg.merge_eps:.0%} in {cfg.grow_patience} rounds"
        if stop:
            self.active = False
            fit.end = it + (cfg.iters - max(cfg.merge_at, 0))
            fit.log(f"growcut stopped at iter {it}: {stop}; {fit.live} joints live, fitting to iter {fit.end}")
        else:
            self.next = it + cfg.merge_refit


CONTROLLERS = {"none": NoMerge, "motion": MotionMerge, "loss": LossMerge, "growcut": GrowCut}


def make_controller(cfg):
    by = cfg.merge_by
    if by == "motion" and cfg.merge_at < 0:
        by = "none"
    if by not in CONTROLLERS:
        raise ValueError(f"merge_by {cfg.merge_by!r}: {sorted(CONTROLLERS)}")
    if by == "loss" and cfg.merge_at < 0:
        by = "none"
    return CONTROLLERS[by](cfg)
