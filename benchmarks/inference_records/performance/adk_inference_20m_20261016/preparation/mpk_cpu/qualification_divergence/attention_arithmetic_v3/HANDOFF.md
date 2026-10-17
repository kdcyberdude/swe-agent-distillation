# Minimal explicit native probability cast

probability_cast.patch changes exactly one numerator expression: cast the unnormalized FP32 exp probability to original BF16 before multiplication with BF16 V converted to FP32. Denominator continues summing the original unrounded FP32 probability. BF16 helper uses explicit cvt.rn.bf16.f32 on both target architectures. Two standard-library checks and actual stagev3 git apply --check pass; no stage/previous candidate was edited and no compiler or GPU ran.

This fixes one concrete omitted native cast. It does not reproduce native online tile maxima/alpha accumulator rescaling, tensorcore P×V summation or3D segmented reduction ordering. Consequently it is not an unchanged-arithmetic/native-exact claim and cannot bypass original strict/native and FP64/model quality gates. Source/reproduction context is sealed separately in onepass_review_v2.
