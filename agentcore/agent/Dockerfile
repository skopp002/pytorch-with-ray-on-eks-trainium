# Board-agent runtime image for Bedrock AgentCore Runtime (linux/arm64).
# Build context = REPO ROOT (CodeBuild, agentcore/codebuild/buildspec.yml), so each use case's
# requirements.txt can become its own test venv. Serves POST /invocations + GET /ping on :8080.
FROM --platform=linux/arm64 public.ecr.aws/docker/library/python:3.12-slim-bookworm

# git for the snapshot repo + diff; ripgrep backs Claude Code's Grep; curl/unzip for the AWS CLI
# (some use-case tests shell out to `aws` against their local emulator, never to real AWS).
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates ripgrep curl unzip procps \
 && curl -sSfL https://awscli.amazonaws.com/awscli-exe-linux-aarch64.zip -o /tmp/awscli.zip \
 && unzip -q /tmp/awscli.zip -d /tmp && /tmp/aws/install && rm -rf /tmp/aws /tmp/awscli.zip \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PORT=8080 \
    TESTENV_ROOT=/opt/testenv AGENT_WORK_DIR=/tmp/work ERGO_STATE_DIR=/tmp/ergo

WORKDIR /app
COPY agentcore/agent/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt

# One venv per use case: usecases/<name>/requirements.txt -> /opt/testenv/<name>
COPY usecases/ /tmp/usecases/
RUN set -e; for req in /tmp/usecases/*/requirements.txt; do \
      name=$(basename "$(dirname "$req")"); \
      python -m venv "/opt/testenv/$name"; \
      "/opt/testenv/$name/bin/pip" install -q pip -r "$req"; \
    done; rm -rf /tmp/usecases

COPY agentcore/agent/*.py ./
RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app /opt/testenv
USER appuser
EXPOSE 8080
ENTRYPOINT ["python", "/app/agent.py"]
