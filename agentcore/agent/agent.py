"""AgentCore Runtime entrypoint for the board-driven coding agent (all LLM calls -> Ergo).

Structure from kaushalavardhanam .github/agentcore/agent/agent.py: validate, de-duplicate per
session, register an async task (``/ping`` reports HealthyBusy so the session outlives the idle
timeout), run the job on a background thread, return ``accepted`` at once, and stop the session
when the job ends.

Payload (from ``ci/board_poll.py``; nothing secret is in it):

    {"job_id": "42-4379641-1a2b3c4d", "bucket": "<JOBS_BUCKET>", "prefix": "agent-jobs/42-4379641-1a2b3c4d",
     "runtime_arn": "arn:aws:bedrock-agentcore:..."}

The rest of the job (issue text, repo snapshot) is read from S3 under ``prefix``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
from typing import Any, Callable, Dict, Optional

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("agentcore.agent")

JOBS_BUCKET = os.environ.get("JOBS_BUCKET", "")
JOBS_PREFIX = "agent-jobs/"
_lock = threading.Lock()
_running: set = set()
_proxy = None


def validate(payload: Dict[str, Any]) -> Dict[str, Any]:
    payload = dict(payload or {})
    jid = str(payload.get("job_id", ""))
    if not re.fullmatch(r"[A-Za-z0-9_.\-]{1,100}", jid):
        raise ValueError("job_id missing or malformed")
    if not JOBS_BUCKET or payload.get("bucket") != JOBS_BUCKET:
        raise ValueError("bucket is not this runtime's JOBS_BUCKET")
    if payload.get("prefix") != f"{JOBS_PREFIX}{jid}":
        raise ValueError(f"prefix must be {JOBS_PREFIX}<job_id>")
    return payload


def proxy():
    global _proxy
    if _proxy is None:
        import ergo_proxy
        _proxy = ergo_proxy.ErgoProxy()
    return _proxy


ROLE = os.environ.get("AGENT_ROLE", "coder")   # set per runtime by deploy.sh: "coder" (Ergo) | "reviewer" (Opus)


def run_job(payload: Dict[str, Any]) -> Dict[str, Any]:
    import claude_runner
    import worker

    fetch, put = worker.s3_io(payload["bucket"], payload["prefix"])
    with tempfile.TemporaryDirectory() as tmp:
        local = os.path.join(tmp, "job.json")
        fetch("input/job.json", local)
        job = json.load(open(local))
    job["job_id"] = payload["job_id"]
    if ROLE == "reviewer":
        import reviewer
        return reviewer.run(job, fetch=fetch, put=put,
                            make_runner=lambda cwd, may_write, env: claude_runner.ClaudeRunner(
                                cwd, None, may_write=may_write, extra_env=env, bedrock_model=reviewer.MODEL))
    import ergo_proxy
    proxy().use_fallback(ergo_proxy.fallback_for(job.get("fallback_model", "")))   # test-only, off by default
    ergo = lambda cwd, may_write, env: claude_runner.ClaudeRunner(  # noqa: E731
        cwd, proxy(), may_write=may_write, extra_env=env)
    put = noting_model(put)   # result.json is uploaded inside run(): correct its model on the way out
    if job.get("mode") == "classify":
        import classify
        return note_model(classify.run(job, fetch=fetch, put=put, make_runner=ergo))
    return note_model(worker.run(job, fetch=fetch, put=put, make_runner=ergo))


def note_model(result: Dict[str, Any]) -> Dict[str, Any]:
    """Record the model that really wrote the code: Ergo, or the test fallback if Bedrock refused Ergo."""
    if _proxy is not None and isinstance(result, dict) and _proxy.fallback_reason:
        result["model"] = _proxy.active
        result["fallback_reason"] = _proxy.fallback_reason
    return result


def noting_model(put: Callable[[str, str], None]) -> Callable[[str, str], None]:
    """``put`` that applies note_model to result.json before uploading it: the bridge, the MR and the
    scoreboard read the uploaded file, not run()'s return value."""
    def put_result(local: str, key: str) -> None:
        if key == "output/result.json":
            with open(local) as fh:
                result = json.load(fh)
            with open(local, "w") as fh:
                json.dump(note_model(result), fh, indent=1)
        put(local, key)
    return put_result


def stop_session(runtime_arn: Optional[str], session_id: Optional[str]) -> None:
    if not (runtime_arn and session_id):
        return
    import boto3
    try:
        boto3.client("bedrock-agentcore").stop_runtime_session(
            agentRuntimeArn=runtime_arn, runtimeSessionId=session_id)
        logger.info("Stopped runtime session %s", session_id)
    except Exception:  # noqa: BLE001 - the idle timeout is the fallback
        logger.exception("StopRuntimeSession failed; the idle timeout will reclaim the session")


def handle(payload: Dict[str, Any], session_id: Optional[str], *,
           add_task: Callable[[str], Any] = lambda name: None,
           complete_task: Callable[[Any], Any] = lambda task: None,
           job: Callable[[Dict[str, Any]], Dict[str, Any]] = run_job,
           stop: Callable[[Optional[str], Optional[str]], None] = stop_session,
           background: bool = True) -> Dict[str, Any]:
    payload = validate(payload)
    key = payload["job_id"]
    with _lock:
        if key in _running:
            return {"status": "already_running", "job": key}
        _running.add(key)
    task = add_task(key)

    def body() -> None:
        try:
            result = job(payload)
            logger.info("Job %s finished: %s", key, result.get("status"))
        except Exception:  # noqa: BLE001 - worker.run writes result.json itself
            logger.exception("Job %s failed", key)
        finally:
            with _lock:
                _running.discard(key)
                idle = not _running
            complete_task(task)
            if idle:
                stop(payload.get("runtime_arn"), session_id)

    if background:
        threading.Thread(target=body, name=key, daemon=True).start()
    else:
        body()
    return {"status": "accepted", "job": key}


def main() -> None:
    from bedrock_agentcore.runtime import BedrockAgentCoreApp

    app = BedrockAgentCoreApp()

    @app.entrypoint
    def invoke(payload, context):  # noqa: ANN001 - SDK signature
        try:
            return handle(payload, getattr(context, "session_id", None),
                          add_task=lambda name: app.add_async_task(name),
                          complete_task=app.complete_async_task)
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}

    # Coder only: warm the Ergo proxy so the first job doesn't wait for LiteLLM to boot.
    if ROLE == "coder":
        threading.Thread(target=lambda: _safe_warm(), daemon=True).start()
    app.run()


def _safe_warm() -> None:
    try:
        proxy().ensure()
        logger.info("Ergo proxy ready")
    except Exception:  # noqa: BLE001 - retried by the first job
        logger.exception("Ergo proxy warm-up failed")


if __name__ == "__main__":
    main()
