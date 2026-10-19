# Complete frozen bootstrap retry

V510 passes all seven regressions, including real POSIX/PAX fractional-time,
mode and hardlink preservation and the GNU-format negative control. Complete
read-only pack-seed plus cache validation finishes in101.60seconds. The native
setup comparison then stops before its first environment because the frozen
code closure lacks `readonly_inputs`; no extraction or environment result is
claimed. Its original receipt, log, validation and failure bytes are retained.

V511 adds only the unchanged qualified `readonly_inputs.py` and `venv_seed.py`
bootstrap dependencies to the frozen closure. The pipeline implementation,
seven regressions, nine servingUID0 native/candidate/native setup comparisons,
initial metadata equality, native Git and private-inode/mutation gates,
complete input validation, resource bounds and original fallback paths remain.
No model/actor/grader/GPU or quality policy changes. The full metadata/Git gate
must pass before complete frozen-preload qualification and any GPU admission.
