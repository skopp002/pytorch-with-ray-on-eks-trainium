"""The reviewer: Opus-only, read-only, and its verdict can't approve over a failing test or a major finding."""
import json
import os

import pytest

import claude_runner
import guard
import reviewer
import worker
from claude_runner import RunResult
from test_worker import MANIFEST, UC, make_store


def verdict(decision, *findings):
    return "BEGIN_REVIEW " + json.dumps({"decision": decision, "summary": "s", "findings": list(findings)}) + " END_REVIEW"


def test_approve_with_major_finding_is_not_an_approval():
    v = reviewer.parse_verdict(verdict("approve", {"severity": "major", "issue": "no test"}))
    assert v["decision"] == "request_changes"
    assert reviewer.parse_verdict(verdict("approve", {"severity": "nit"}))["decision"] == "approve"


@pytest.mark.parametrize("text", ["no block", verdict("lgtm")])
def test_bad_verdicts_raise(text):
    with pytest.raises(ValueError):
        reviewer.parse_verdict(text)


def test_backends_are_exclusive_and_reviewer_is_claude_on_bedrock():
    with pytest.raises(ValueError):
        claude_runner.ClaudeRunner("/tmp", None, may_write=lambda p: False)
    env = claude_runner.bedrock_claude_env(reviewer.MODEL)
    assert reviewer.MODEL == "global.anthropic.claude-opus-5-5"
    assert env["CLAUDE_CODE_USE_BEDROCK"] == "1" and "ANTHROPIC_BASE_URL" not in env
    with pytest.raises(ValueError):
        claude_runner.bedrock_claude_env("global.amazon.ergo-1.0")


class ReviewRunner:
    def __init__(self, cwd, may_write, env, text=None):
        assert not may_write(f"{UC}/panels/07_ray/train.py")        # reviewer can't write anything
        self.text = text

    def run(self, prompt, *, system_append, max_turns):
        assert "```diff" in prompt and "BEGIN_REVIEW" in system_append
        return RunResult(ok=True, subtype="success", text=self.text or verdict("approve"), turns=4)


def run_review(tmp_path, monkeypatch, manifest=MANIFEST):
    monkeypatch.setattr(worker, "WORK", str(tmp_path / "work"))
    store, fetch, put = make_store(tmp_path, {f"{UC}/usecase.yaml": manifest, f"{UC}/AGENT.md": "rules\n"})
    res = reviewer.run({"job_id": "r1", "issue_iid": 7, "title": "t", "body": "panel: 07", "labels": [],
                        "diff": "+x"}, fetch=fetch, put=put, make_runner=ReviewRunner)
    assert json.loads((store / "output" / "result.json").read_text())["decision"] == res["decision"]
    return res


def test_review_approves_when_tests_pass(tmp_path, monkeypatch):
    res = run_review(tmp_path, monkeypatch)
    assert res["status"] == "reviewed" and res["decision"] == "approve" and res["verify"][0]["rc"] == 0


def test_review_cannot_approve_over_failing_verify(tmp_path, monkeypatch):
    import sys
    failing = MANIFEST.replace("sys.exit(0)", "sys.exit(3)")
    assert "sys.exit(3)" in failing
    res = run_review(tmp_path, monkeypatch, failing)
    assert res["decision"] == "request_changes" and res["findings"][-1]["severity"] == "blocker"


def test_iam_keeps_the_models_apart():
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    load = lambda f: json.load(open(os.path.join(here, "iam", f)))  # noqa: E731
    # every model resource a role may invoke (project/default, which the Responses API also checks, names no model)
    models = lambda pol: [r for st in pol["Statement"] if any(a.startswith("bedrock:InvokeModel") for a in st["Action"])
                          for r in ([st["Resource"]] if isinstance(st["Resource"], str) else st["Resource"])
                          if ":project/" not in r]  # noqa: E731
    coder, rev = models(load("runtime-policy.json")), models(load("reviewer-policy.json"))
    assert coder and all("ergo" in r for r in coder) and not any("anthropic" in r for r in coder)
    assert rev and all("claude-opus-5-5" in r for r in rev) and not any("ergo" in r for r in rev)


def test_reviewer_has_no_write_tools_only_the_coder_does():
    review = claude_runner.ClaudeRunner("/tmp", None, may_write=lambda p: False, bedrock_model=reviewer.MODEL)
    allowed, denied = review.tools()
    assert not set(allowed) & set(guard.WRITE_TOOLS) and set(guard.WRITE_TOOLS) <= set(denied)
    assert "Bash" in allowed and "Read" in allowed                 # it can still read and re-run the tests

    class Proxy:
        key = "k"
    allowed, _ = claude_runner.ClaudeRunner("/tmp", Proxy(), may_write=lambda p: True).tools()
    assert set(guard.WRITE_TOOLS) <= set(allowed)


@pytest.mark.parametrize("raw,scores,score", [
    ({"correctness": 5, "tests": 4, "scope_safety": 5, "code_quality": 4, "docs": 3}, None, 84),
    ({"correctness": 9, "tests": 0, "scope_safety": "5", "code_quality": 4, "docs": 2}, {"correctness": 5, "tests": 1,
     "scope_safety": 5, "code_quality": 4, "docs": 2}, 68),           # clamped to 1-5
    ({"correctness": 5}, {"correctness": 5}, None),                  # incomplete: no overall
    (None, {}, None),
])
def test_quality_score_is_computed_by_the_harness(raw, scores, score):
    got = reviewer.parse_scores(raw)
    assert got["score"] == score and got["scores"] == (scores if scores is not None else raw)


def test_verdict_carries_the_scores():
    five = dict.fromkeys(reviewer.DIMENSIONS, 4)
    v = reviewer.parse_verdict("BEGIN_REVIEW " + json.dumps({"decision": "approve", "summary": "s", "findings": [],
                                                             "scores": five}) + " END_REVIEW")
    assert v["score"] == 80 and v["scores"] == five
