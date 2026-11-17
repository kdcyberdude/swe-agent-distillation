# E4B local grading environment repair

The original local split image passed only 74/129 supplied-reference controls.
The official subprocess backend inherits `/opt/adk` packages through each task's
`system_site_packages=True` virtual environment, while the official
`install_test_dependencies` helper returns immediately for that backend.
The base image lacks `inline_snapshot` and `dirty_equals`; these account for
28 and 9 missing-import reports respectively (some overlap).

Two isolated CPU-only dependency layers were checked against the same 129
unchanged reference controls. Neither changed any existing Python package,
verifier assertion, snapshot, tool, model setting, or network restriction.

- Minimal supplied-wheel layer: **104/129 pass**, 30 recovered controls and zero
  regressions relative to the original 74. It adds `inline-snapshot==0.35.4`,
  `dirty-equals==0.11`, `asttokens==3.0.2` and `executing==2.2.1`. Use image
  `gemma-swe-adk-eval:20261106-provided-fastapi`, immutable ID
  `sha256:825ec35eb69b3c93537c481698ffaaef33443a4450b6a5a0e9a0be1ddda93cf9`.
- Exact declared FastAPI pin plus Requests' HTTPbin dependencies: **103/129
  pass**, 29 recovered controls and zero original-control regressions. It uses
  `dirty-equals==0.9.0`, adds the declared HTTPbin test packages and their runtime
  dependencies, and loses the minimal layer's pass on canonical task #62,
  `fastapi_14356`. There are no additional passes. Image ID
  `sha256:7654ff28a0d1427289714ed175317e50f6e92ffd6dac630be8c2d35b8fb81054`.

The minimal layer follows the organizer setup's selection of the newest
available supplied wheel. FastAPI's 43 snapshots that declare these packages
instead pin `dirty-equals==0.9.0` and require `inline-snapshot>=0.21.1`.
This version mismatch is explicit; the supplied-wheel layer is a measured
local environment repair, not certification of private competition parity.

The minimal layer still fails 25 controls: Requests 10, Rich 8, FastAPI 6 and
HTTPX 1. Both repaired layers eliminate missing-import reports. The remaining
failures must stay separate from acting-model failures; do not claim every
remaining failure has been proved to be environmental.

## Reproduce

`benchmarks/official_adk/test_environment.py` stages fixed wheel filenames,
records SHA256 digests, fixes the base image to its immutable local ID, builds
with Docker network disabled and a 4-CPU/12-GiB bound, and rejects any change
to pre-existing installed package versions. The resulting image retains
`/opt/gemma-test-environment/packages.json` with before/after versions and hashes.
The image needs no runtime monkeypatch; pass `--image` to the existing runner.

```sh
DOCKER_BUILDKIT=0 uv run --no-project benchmarks/official_adk/test_environment.py \
  --wheelhouse /home/kd/Desktop/proj/gemma_swe/data/wheels \
  --output /alex/gemma_swe_artifacts/NEW-UNUSED-environment-build \
  --variant provided-fastapi \
  --tag gemma-swe-adk-eval:NEW-UNUSED-provided-fastapi
```

The exact-pin comparison additionally needed two authorized wheels from
official PyPI because the supplied wheelhouse has only dirty-equals 0.11 and a
Python 3.13 greenlet wheel. New supplemental files remain under
`/alex/gemma_swe_artifacts/e4b_skill_accuracy_20261106/environment/supplemental-wheels/`:

- `dirty_equals-0.9.0-py3-none-any.whl`, SHA256
  `ff4d027f5cfa1b69573af00f7ba9043ea652dbdce3fe5cbe828e478c7346db9c`.
- `greenlet-3.5.6-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl`, SHA256
  `975736b002ed080d124cf81a79cb7e05cb26d6b3f5c7a7b651c0fcce70353aa1`.

Origin URLs and PyPI-published digests are retained beside those wheels.
The original data/wheelhouse and historical control bytes remain unchanged.
The exact comparison is reproducible with `--variant declared-testdeps` and
both wheelhouse directories. It adds 12 previously absent distributions;
the thirteenth wheel was already satisfied without a version change.

Core versions are unchanged: swegemma 0.2.11, adk-submission 0.2.13,
adk-eval-core 0.1.0, google-adk 1.36.1, google-genai 2.11.0, pytest 8.4.2.
Focused CPU regression tests: 2 passed. Full controls and sanitized comparison
are retained under the environment artifact root, including
`control-comparison.json`, `inline-dirty-controls/`,
`exact-dependency-controls/`, `build-context/` and `minimal-build-context/`.
Private evaluator inputs and raw verifier contents are not committed or
provided to acting models.

## Negative controls and scoring coverage

Corrected evaluator-only probes ran 18 empty/unrelated-file candidates on nine
development tasks. Canonical #44, `requests_7315`, passed with either candidate;
the other probes were rejected. The initial failed wrapper attempt remains in
`environment/validity-probes-attempt1/`; successful public-API probes are in
`environment/validity-probes-attempt2/`. No verifier assertion or test changed.

A complete unchanged-source sweep then covered all 129 tasks. Five tasks pass
without a repair. Among the 104 passing reference controls, another task has no
usable negative-control result. The frozen evaluator-side scoring mask therefore
contains **98 tasks where the reference passes and unchanged source is rejected**:
61 development and 37 held out. Its negative control scores zero and its reference
control scores one. The mask and both control-file hashes are preserved in
`benchmarks/official_adk/skill_eval/scoring-mask.json`.

Agents still attempt all selected public tasks. Reports retain the raw 129-task
denominator, and separately report resolution on the 98 regression-test tasks.
Only the latter selects skill candidates; empty-code passes cannot count as a
skill gain. This qualification is based on evaluator controls, not model outcomes.
The competition verifier itself is unchanged. Neither score certifies private
competition parity or proves complete semantic coverage of the requested issues.

A separate fixed-category diagnostic observer also exited before producing
completed control results. Its partial counters are insufficient to classify
the remaining 25 failures. Previous network-related evidence remains a lead,
not proof that every Requests failure is environmental. No grading rules,
assertions, external-network access or private tests were changed to obtain
the 104/129 control result.
