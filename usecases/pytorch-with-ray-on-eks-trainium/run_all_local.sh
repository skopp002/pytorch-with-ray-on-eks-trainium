#!/usr/bin/env bash
# Run every panel on this laptop against the laptop stack (AWS emulator + 3-node Ray),
# in panel order, and report PASS / FAIL / SKIP with timings.
#
#   uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python -r requirements.txt
#   ./run_all_local.sh            # brings the laptop stack up, leaves it running (KEEP=0 to stop it)
#
# Isolation: everything runs with `python -m comic.laptop env` -- fake AWS credentials,
# AWS_ENDPOINT_URL -> the local emulator, and a private KUBECONFIG -- so nothing here can
# reach your real AWS account or the cluster in your normal kubeconfig.
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
"$PY" -m comic.laptop up >/dev/null || { echo "laptop stack failed to start"; exit 1; }
eval "$("$PY" -m comic.laptop env)"
LOG=$COMIC_STATE_DIR/logs; mkdir -p "$LOG"
export PIP_IN_RUNTIME_ENV=${PIP_IN_RUNTIME_ENV:-0}   # deps already in the venv; the notebook shows the pip path
TR="--master-addr 127.0.0.1"
have_k8s() { kubectl get --raw=/readyz --request-timeout=5s >/dev/null 2>&1; }

declare -a RESULTS
run() {  # run <id> <description> <command...>
  local id=$1 desc=$2 t0=$SECONDS; shift 2
  printf '%-4s %-60s ' "$id" "$desc"
  if "$@" </dev/null >"$LOG/$id.log" 2>&1 && grep -q SUCCESS "$LOG/$id.log"; then
    printf 'PASS %4ss\n' $((SECONDS - t0)); RESULTS+=("PASS")
  else
    printf 'FAIL %4ss  (see %s)\n' $((SECONDS - t0)) "$LOG/$id.log"; RESULTS+=("FAIL")
  fi
}
skip() { printf '%-4s %-60s SKIP       (%s)\n' "$1" "$2" "$3"; RESULTS+=("SKIP"); }

if have_k8s; then run 01 "DevOps handoff check (kubectl, read-only)" ./panels/01_racks_go_in/check_handoff.sh
else skip 01 "DevOps handoff check" "no Kubernetes: opt-in laptop/k8s_up.sh"; fi
run 02 "ray job submit, no SSH" ./panels/02_ml_engineer_logs_in/submit.sh
run 03 "each layer answers its own question" python panels/03_meet_the_layers/who_owns_what.py
if have_k8s; then run 04 "control plane, ports, pod -> worker (dry-run)" ./panels/04_kubernetes_sets_the_table/inspect_control_plane.sh
else skip 04 "control plane inspection" "no Kubernetes: opt-in laptop/k8s_up.sh"; fi
run 05 "EKS managed brain (AWS emulator)" ./panels/05_eks_runs_the_brain/eks_brain.sh
run 06 "torchrun FSDP2, 4 ranks" torchrun --nproc-per-node 4 $TR --master-port 29510 panels/06_pytorch_wants_to_do_science/fsdp_torchrun.py
hang_demo() {  # expected: torchrun fails, and all 3 survivors report the blocked collective
  ! torchrun --nproc-per-node 4 $TR --master-port 29511 panels/06_pytorch_wants_to_do_science/fsdp_torchrun.py \
      --kill-rank 3 --timeout-s 15 >"$LOG/06b.inner" 2>&1 || return 1
  [ "$(grep -o 'collective failed' "$LOG/06b.inner" | wc -l | tr -d ' ')" = 3 ] &&
    echo "SUCCESS: 3 survivors blocked, then died"
}
run 06b "torchrun: one rank lost -> collective hangs -> job dies" hang_demo
run 07 "Ray Train FSDP: crash -> restart -> resume from S3 checkpoint" bash -c "
  python panels/07_ray_steps_in/ray_train_fsdp.py --kill-worker 1 --kill-at-step 60 >$LOG/07.inner 2>&1 &&
  grep -q 'RESUMED from checkpoint' $LOG/07.inner && grep -q 'URI for Ray Serve: s3://' $LOG/07.inner && echo SUCCESS"
run 08 "tasks (stateless) vs actors (stateful)" python panels/08_tasks_and_actors/tasks_and_actors.py
run 09 "Ray Serve: load S3 checkpoint, /chat, autoscale" python panels/09_ray_serve_takes_it_live/serve_chat.py
if python -c "import vllm" 2>/dev/null && python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  run 10 "ray.serve.llm + vLLM engine (GPU)" python panels/10_engine_inside_the_replica/serve_llm_engine.py --engine vllm
else
  run 10 "ray.serve.llm LLMConfig (no GPU here: config check)" python panels/10_engine_inside_the_replica/serve_llm_engine.py --engine vllm --check
fi
run 11 "HyperPod (emulated API) + ray job submit + hang detection" env TARGET=local ./panels/11_or_let_hyperpod_run_ray/submit.sh
run 12 "device-agnostic DDP (cuda/nccl | neuron | cpu/gloo)" torchrun --nproc-per-node 2 $TR --master-port 29512 panels/12_the_muscle_underneath/device_agnostic_train.py
run 12b "Ray Train on (emulated) Trainium: NEURON_RT_VISIBLE_CORES" python panels/12_the_muscle_underneath/ray_on_trainium.py
run 13 "whole stack: train -> S3 -> serve -> Prometheus" ./panels/13_the_whole_stack/run_whole_stack.sh
run YAML "all manifests vs KubeRay/Prometheus CRDs" python tools/validate_manifests.py

[[ "${KEEP:-1}" == 0 ]] && "$PY" -m comic.laptop down >/dev/null
p=$(printf '%s\n' "${RESULTS[@]}" | grep -c PASS); f=$(printf '%s\n' "${RESULTS[@]}" | grep -c FAIL); s=$(printf '%s\n' "${RESULTS[@]}" | grep -c SKIP)
echo "---"; echo "$p passed, $f failed, $s skipped. Logs: $LOG"
exit $(( f > 0 ))
