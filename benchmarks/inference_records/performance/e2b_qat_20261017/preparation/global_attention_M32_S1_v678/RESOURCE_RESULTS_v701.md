# One-stage resource hypothesis not met

Corrected CPU687 exits0 after17.407s; all five candidate CPU regressions pass before compilation. Independent closure verifies20source pins, all four explicitSM89/SM120 bindings and original BF16-input/FP32-MMA/no-CUDA-module/shared-limit guards, retaining46files/4,457,657bytes. The original CPU678fixture failure remains byte-preserved.

Both control three-stage and candidate one-stage M32/K32/four-warp kernels allocate98,304bytes of shared storage per block on both targets. The proposed reduction in shared storage did not occur. With retained102,400bytes perSM, the shared-memory residency upper bound stays one block for both; achieved occupancy and register/spill behavior are unmeasured. A different cubin is not a speed result. No GPU probe or serving integration is admitted on this shared-storage hypothesis; numerical, timing, MFU and quality remain unqualified.
