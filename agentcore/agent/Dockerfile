# Board-agent runtime image for Bedrock AgentCore Runtime (linux/arm64).
# Build context = REPO ROOT (CodeBuild, agentcore/codebuild/buildspec.yml), so each use case's
# requirements.txt can become its own test venv. Serves POST /invocations + GET /ping on :8080.
FROM --platform=linux/arm64 public.ecr.aws/docker/library/python:3.12-slim-bookworm

# git for the snapshot repo + diff; ripgrep backs Claude Code's Grep; curl/unzip for the AWS CLI
# (some use-case tests shell out to `aws` against their local emulator, never to real AWS).
# bubblewrap: Claude Code's sandbox for CLAUDE_CODE_SUBPROCESS_ENV_SCRUB=1 (the agent's Bash/pytest run
# without the runtime's credentials). Without it the CLI refuses to start.
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates ripgrep curl unzip procps bubblewrap \
 && curl -sSfL https://awscli.amazonaws.com/awscli-exe-linux-aarch64.zip -o /tmp/awscli.zip \
 && unzip -q /tmp/awscli.zip -d /tmp && /tmp/aws/install && rm -rf /tmp/aws /tmp/awscli.zip \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PORT=8080 \
    TESTENV_ROOT=/opt/testenv AGENT_WORK_DIR=/tmp/work ERGO_STATE_DIR=/tmp/ergo

WORKDIR /app
COPY agentcore/agent/requirements.txt agentcore/agent/constraints.txt ./
RUN pip install -r requirements.txt -c constraints.txt

# One venv per use case: usecases/<name>/requirements.txt -> /opt/testenv/<name>, stamped with the sha256
# of its requirements. A use case that is new, or whose branch changed requirements.txt, gets a venv
# built at job time instead (worker.ensure_venv, under /tmp/testenv).
# AgentCore caps images at 2048 MB (fixed quota). PyPI's linux/arm64 torch wheels pull several GB of
# CUDA libraries (nvidia-*) the CPU-only microVM can't use, so torch comes from PyTorch's CPU index
# first: `torch==X` in requirements.txt is then already satisfied by `X+cpu`.
COPY usecases/ /tmp/usecases/
RUN set -e; for req in /tmp/usecases/*/requirements.txt; do \
      name=$(basename "$(dirname "$req")"); \
      python -m venv "/opt/testenv/$name"; \
      pip="/opt/testenv/$name/bin/pip"; \
      torch=$(grep -E '^torch==' "$req" | head -1 | cut -d'#' -f1 | tr -d ' '); \
      if [ -n "$torch" ]; then "$pip" install -q --index-url https://download.pytorch.org/whl/cpu "$torch"; fi; \
      "$pip" install -q pip -r "$req"; \
      if "$pip" list 2>/dev/null | grep -qi '^nvidia-'; then echo "CUDA wheels slipped in for $name" >&2; exit 1; fi; \
      find "/opt/testenv/$name" -name '__pycache__' -prune -exec rm -rf {} +; \
      sha256sum "$req" | cut -d' ' -f1 > "/opt/testenv/$name/.requirements.sha256"; \
    done; rm -rf /tmp/usecases /root/.cache

# No `chown -R` over /app or /opt/testenv: that would copy every file into a new layer (it doubled the
# image once). The venvs only need to be readable; jobs write under /tmp.
COPY agentcore/agent/*.py ./
# Fail the build, not the first issue, if the Ergo proxy (LiteLLM) can't serve requests.
RUN python /app/ergo_proxy.py --selftest && rm -rf /tmp/ergo
RUN useradd --create-home --uid 10001 appuser
USER appuser
EXPOSE 8080
ENTRYPOINT ["python", "/app/agent.py"]
