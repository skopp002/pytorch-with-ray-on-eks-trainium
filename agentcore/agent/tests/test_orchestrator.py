import pytest

import orchestrator as o

ok = lambda p: p.startswith("uc/")  # noqa: E731


def plan(*tasks):
    import json
    return "BEGIN_PLAN " + json.dumps({"subtasks": list(tasks)}) + " END_PLAN"


def t(i, files, deps=()):
    return {"id": i, "title": f"task {i}", "files": files, "depends_on": list(deps)}


def test_parse_orders_by_dependency():
    tasks = o.parse_plan(plan(t("b", ["uc/b.py"], ["a"]), t("a", ["uc/a.py"])), ok)
    assert [x["id"] for x in tasks] == ["a", "b"]


@pytest.mark.parametrize("text", [
    "no plan here", plan(), plan(t("a", ["other/x.py"])), plan(t("a", ["uc/*.py"])),
    plan(t("a", ["uc/a.py"]), t("a", ["uc/b.py"])), plan(t("a", ["uc/a.py"], ["zz"])),
    plan(t("a", ["uc/a.py"], ["b"]), t("b", ["uc/b.py"], ["a"])),
    plan(*[t(f"x{i}", [f"uc/{i}.py"]) for i in range(o.MAX_SUBTASKS + 1)]),
])
def test_parse_rejects(text):
    with pytest.raises(ValueError):
        o.parse_plan(text, ok)


def test_waves_parallel_but_never_share_a_file():
    tasks = o.parse_plan(plan(t("a", ["uc/a.py"]), t("b", ["uc/b.py"]), t("c", ["uc/a.py", "uc/c.py"]),
                              t("d", ["uc/d.py"], ["b"])), ok)
    w = [[x["id"] for x in wave] for wave in o.waves(tasks, parallel=3)]
    assert w[0] == ["a", "b"]                 # independent -> together
    assert "c" not in w[0]                    # shares uc/a.py with a -> later
    assert sorted(sum(w, [])) == ["a", "b", "c", "d"]
    assert [len(x) for x in o.waves(tasks, parallel=1)] == [1, 1, 1, 1]
