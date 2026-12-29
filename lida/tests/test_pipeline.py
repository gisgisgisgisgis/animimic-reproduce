"""The experiment runner on toy steps: views, sharing, caching, {ref} values, failures. CPU only, a few seconds."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from animamimic.pipeline import steps as S  # noqa: E402
from animamimic.pipeline.config import expand_variants, parse_set, step_settings  # noqa: E402
from animamimic.pipeline.runner import Runner, plan, summary  # noqa: E402

CALLS = []


@S.step("toy_src")
def toy_src(ctx):
    def go(ctx):
        CALLS.append(("src", ctx.s.get("n")))
        (ctx.dir / "data.txt").write_text(str(ctx.s.get("n", 1)))
        (ctx.dir / "sub").mkdir()
        (ctx.dir / "sub" / "a.txt").write_text("a")
    return [go]


@S.step("toy_fit", replaces=("fit.json",), result="fit.json")
def toy_fit(ctx):
    def go(ctx):
        n = int((ctx.dir / "data.txt").read_text())
        CALLS.append(("fit", ctx.s.get("k")))
        k = ctx.s.get("k", 1)
        if k == "boom":
            raise RuntimeError("boom")
        json.dump({"joints_left": n * k}, open(ctx.dir / "fit.json", "w"))
    return [go]


@S.step("toy_shell")
def toy_shell(ctx):
    return [[sys.executable, "-c", f"open('{ctx.dir}/shell.txt', 'w').write('{ctx.s.get('msg', 'hi')}')"]]


@S.step("toy_overwrite")
def toy_overwrite(ctx):
    def go(ctx):  # writes through a link without declaring it in replaces: must fail, not corrupt the source
        (ctx.dir / "data.txt").write_text("corrupt")
    return [go]


def cfg(**kw):
    c = {"name": "toy", "inputs": {"a": {}}, "steps": ["toy_src", "toy_fit", "toy_shell"],
         "toy_src": {"n": 2}, "toy_fit": {"k": 3}}
    c.update(kw)
    return c


@pytest.fixture
def machine(tmp_path):
    return {"work": str(tmp_path), "python": {"main": sys.executable}, "cpu_only": True}


def run(c, machine):
    CALLS.clear()
    chains = plan(c)
    Runner(c, machine, jobs=2, log=lambda *a: None).run(chains)
    return chains


def test_views_sharing_and_cache(machine, tmp_path):
    c = cfg(variants={"x": {}, "y": {"toy_fit.k": 5}})
    chains = run(c, machine)
    assert summary(chains)[1]
    assert CALLS.count(("src", 2)) == 1  # shared by both variants
    x = tmp_path / "exp" / "toy" / "a" / "x"
    y = tmp_path / "exp" / "toy" / "a" / "y"
    assert json.load(open(x / "fit.json"))["joints_left"] == 6
    assert json.load(open(y / "fit.json"))["joints_left"] == 10
    assert (x / "data.txt").is_symlink() and (x / "sub").is_dir() and (x / "sub" / "a.txt").is_symlink()
    assert (x / "shell.txt").read_text() == "hi"
    run(c, machine)
    assert CALLS == []  # all cached
    run({**c, "toy_shell": {"msg": "yo"}}, machine)
    assert CALLS == []  # only the python-less shell step re-ran
    assert (tmp_path / "exp" / "toy" / "a" / "x" / "shell.txt").read_text() == "yo"


def test_ref_waits_for_other_variant(machine, tmp_path):
    c = cfg(variants={"dep": {"toy_fit.k": {"ref": "src/toy_fit", "key": "joints_left"}}, "src": {}})
    chains = run(c, machine)
    assert summary(chains)[1]
    dep = tmp_path / "exp" / "toy" / "a" / "dep"
    assert json.load(open(dep / "fit.json"))["joints_left"] == 2 * 6


def test_failure_is_contained(machine, tmp_path):
    c = cfg(variants={"bad": {"toy_fit.k": "boom"}, "good": {},
                      "after": {"toy_fit.k": {"ref": "bad/toy_fit", "key": "joints_left"}}})
    chains = run(c, machine)
    status = {ch.variant: ch.failed for ch in chains}
    assert status["good"] is None and "boom" in status["bad"] and status["after"]
    folder = next((tmp_path / "steps").glob("toy_fit-*/.failed"))
    assert "boom" in folder.read_text()


def test_write_through_link_fails(machine, tmp_path):
    c = cfg(steps=["toy_src", "toy_overwrite"])
    chains = run(c, machine)
    assert chains[0].failed
    src = next(p for p in (tmp_path / "steps").glob("toy_src-*") if p.is_dir())
    assert (src / "data.txt").read_text() == "2"


def test_config_helpers():
    assert parse_set(["a.b=3", "c=[1, 2]", "d=none"]) == {"a.b": 3, "c": [1, 2], "d": "none"}
    v = dict(expand_variants({"variants": {"a": {"x": 1}, "b": {"extends": "a", "y": 2}}, "sweep": {"s.seed": [0, 1]}}))
    assert v["b[seed=1]"] == {"x": 1, "y": 2, "s.seed": 1}
    s = step_settings({"bake": {"a": 1}, "bake@two": {"b": 2}}, {"steps": {"bake": {"a": 3}}}, "bake@two")
    assert s == {"a": 3, "b": 2}


OOM_LEFT = {"n": 0}


@S.step("toy_oom")
def toy_oom(ctx):
    return [[sys.executable, "-c",
             "import sys; n = int(sys.argv[1]);\n"
             "print('torch.OutOfMemoryError: CUDA out of memory') if n > 0 else open(sys.argv[2], 'w').write('ok');\n"
             "sys.exit(1 if n > 0 else 0)", str(OOM_LEFT["n"]), f"{ctx.dir}/oom.txt"]]


def test_oom_is_retried(machine, tmp_path):
    OOM_LEFT["n"] = 1  # fails once with an OOM message, then (re-planned command) succeeds
    c = cfg(steps=["toy_src", "toy_oom"])
    chains = plan(c)
    r = Runner(c, machine, jobs=1, log=lambda *a: None)
    orig = S.STEPS["toy_oom"].fn

    def once(ctx):  # the second attempt builds its command after the first failed
        cmds = orig(ctx)
        OOM_LEFT["n"] = 0
        return cmds
    S.STEPS["toy_oom"].fn = once
    try:
        r.run(chains)
    finally:
        S.STEPS["toy_oom"].fn = orig
    assert summary(chains)[1] and r.oom_tries and (tmp_path / "exp" / "toy" / "a" / "default" / "oom.txt").exists()
