# Same-tree attention reduction screen

This changes the two existing128-thread dot reductions from seven block barriers
per tree to two plus the caller's unchanged final barrier. Stages64 and32 use
the original FP32 additions; stages16,8,4,2,1 use warp0 shuffles in the same
binary tree. Query products, softmax passes, maximum, BF16 probability cast,
sequential denominator/value accumulation, masks/windows and final BF16 casts
remain unchanged. The owner-store body remains byte-identical.

The bounded standalone operation screen uses actual model Q/K/V and output
fixtures retained by V62. It requires exact BF16 agreement with the current
callback and captured output, finite native/current/candidate outputs, and
independent represented-input FP64 relative-L2 <=.01 and max-error/RMS <=.1.
Native comparison uses the pinned original vLLM unified Triton2D attention on
identical represented tensors/options; this is an operation control, not a
production3D decode performance baseline. Declare all limits before execution.
Record error distributions, outliers and paired current/candidate CUDA-event
screens. No full-model, serving, long-context or600s qualification follows.

CPU tests prove the binary-tree correspondence on finite FP32 values and check
source preservation; GPU checks must verify the actual compiled outputs. Model
admission requires successful closure of this screen. Source33 stays unchanged.
