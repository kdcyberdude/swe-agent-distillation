#!/bin/bash
# run_grade.sh <image> <data_dir> <ids.json> <workdir> [modes...]
# Official verifier, subprocess sandbox, on docker network train-blackhole (no outside access).
# <data_dir> holds tasks.jsonl + snapshots/; only this grader container mounts it.
set -euo pipefail
IMG=$1; DATA=$2; IDS=$3; WORK=$4; shift 4
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK"
exec docker run --rm --label external_eval=1 --name "external-eval-grade-$(date +%s)-$$" \
  --network "${GRADE_NETWORK:-train-blackhole}" --cpus "${GRADE_CPUS:-8}" --memory 32g --shm-size 4g \
  -e CUDA_VISIBLE_DEVICES= -e GEMMA_SWE_DATA_DIR=/private-input/data -e GEMMA_SWE_WHEELS_DIR=/public-wheels \
  -e PYTHONDONTWRITEBYTECODE=1 -e TMPDIR=/kaggle/working/tmp -e HF_HUB_OFFLINE=1 \
  -e GRADE_CONCURRENCY="${GRADE_CONCURRENCY:-4}" \
  -v /alex/gemma_swe_artifacts/inkling_rollouts/campaign/sources:/reproduction:ro \
  -v "$DATA":/private-input/data:ro -v /home/kd/Desktop/proj/gemma_swe/data/wheels:/public-wheels:ro \
  -v "$WORK":/kaggle/working -v "$HERE/grade.py":/grade.py:ro -v "$IDS":/ids.json:ro \
  --entrypoint /opt/adk/bin/python "$IMG" /grade.py /ids.json "$@"
