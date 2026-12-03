import pytest

import agent


@pytest.fixture(autouse=True)
def bucket(monkeypatch):
    monkeypatch.setattr(agent, "JOBS_BUCKET", "jobs-bkt")


def payload(**kw):
    p = {"job_id": "5-9-abcd", "bucket": "jobs-bkt", "prefix": "agent-jobs/5-9-abcd", "runtime_arn": "arn:x"}
    p.update(kw)
    return p


@pytest.mark.parametrize("bad", [{"bucket": "other"}, {"prefix": "agent-jobs/other"}, {"job_id": "../x"}])
def test_validate_rejects(bad):
    with pytest.raises(ValueError):
        agent.validate(payload(**bad))


def test_handle_runs_job_and_stops_session():
    seen, stopped = [], []
    out = agent.handle(payload(), "sess-1", job=lambda p: seen.append(p) or {"status": "changes"},
                       stop=lambda arn, sid: stopped.append((arn, sid)), background=False)
    assert out == {"status": "accepted", "job": "5-9-abcd"}
    assert seen and stopped == [("arn:x", "sess-1")]
