#!/bin/bash
# Rendered by `solo ml run`: solo fills in the placeholders in double braces, the rest
# is plain bash. The rendered copy is kept next to the run as job.sbatch.
#SBATCH --job-name={{job_name}}
#SBATCH --output={{run_dir}}/train.log
# Keep the log of the first attempt when Slurm requeues the job.
#SBATCH --open-mode=append
#SBATCH --chdir={{run_dir}}/{{task_dir}}
#SBATCH --partition={{partition}}
#SBATCH --time={{time}}
#SBATCH --cpus-per-task={{cpus}}
#SBATCH --mem={{mem}}
# GPUs, --requeue and the `extra` list from task.toml:
{{sbatch_extra}}
set -euo pipefail

RUN_DIR={{run_dir}}
PYTHON=$RUN_DIR/.venv/bin/python
finish() {
    local code=$?
    # Record how the job ended, so `solo ml status` and `solo ml clean` work even without sacct.
    echo "$code" > "$RUN_DIR/.solo-exit"
    # Save the log and all outputs to MLflow, so the run folder can be deleted.
    if [ -x "$PYTHON" ]; then
        "$PYTHON" -m solo_ml_common.save_run "$RUN_DIR" ||
            echo "== solo ml: NOT everything is in MLflow, keep $RUN_DIR"
    fi
    exit "$code"
}
trap finish EXIT
# Slurm sends TERM on cancel and timeout: exit with the usual signal code, not 0.
trap 'exit 143' TERM
trap 'exit 130' INT
rm -f "$RUN_DIR/.solo-exit"
# The files solo uploaded, so that archive.py can tell them from what the job writes.
if [ ! -f "$RUN_DIR/.solo-files" ]; then
    (cd "$RUN_DIR" && find . -name .venv -prune -o -type f ! -name '.solo-files*' -print) > "$RUN_DIR/.solo-files.tmp"
    mv "$RUN_DIR/.solo-files.tmp" "$RUN_DIR/.solo-files"
fi

echo "== solo ml: {{task}} run {{run_id}} (job $SLURM_JOB_ID on $(hostname), $(date -Is))"

# Keep everything big on lustre: home on the cluster is tiny.
export UV_CACHE_DIR={{uv_cache_dir}}
export UV_PYTHON_INSTALL_DIR={{root}}/uv_python
export UV_PROJECT_ENVIRONMENT=$RUN_DIR/.venv
export UV_LINK_MODE=hardlink
export XDG_CACHE_HOME={{root}}/cache
export YOLO_CONFIG_DIR={{root}}/cache/ultralytics
export MPLCONFIGDIR={{root}}/cache/matplotlib
export SOLO_DATA_DIR={{root}}/data
mkdir -p "$SOLO_DATA_DIR" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"

# Metadata for the training code (MLflow run name, tags, ...).
export SOLO_TASK={{task}}
export SOLO_RUN_ID={{run_id}}
export SOLO_RUN_DIR=$RUN_DIR
export SOLO_GIT_SHA={{git_sha}}
export MLFLOW_EXPERIMENT_NAME={{task}}
export MLFLOW_DISABLE_AGENT_HINT=1
export MLFLOW_DISABLE_TELEMETRY=true

# Secrets (MLflow credentials, ...) live on the cluster only, never in the repo.
if [ -f "$HOME/.config/solo-ml/env" ]; then
    set -a; source "$HOME/.config/solo-ml/env"; set +a
fi

# Variables from config.toml [hpc.env] and the task's [env] table.
{{env_exports}}

if ! command -v uv >/dev/null 2>&1; then
    export PATH="$HOME/.local/bin:$PATH"
fi

# After a requeue: the earlier attempt's "saved" tag does not cover what this one writes.
if [ -f "$RUN_DIR/.solo-mlflow/run_id" ] && [ -x "$PYTHON" ]; then
    "$PYTHON" -m solo_ml_common.save_run --mark-unsaved "$RUN_DIR"
fi

uv sync --frozen
cat <<'SOLO_COMMAND'
== solo ml: running: uv run --frozen {{command}}
SOLO_COMMAND
uv run --frozen {{command}}
