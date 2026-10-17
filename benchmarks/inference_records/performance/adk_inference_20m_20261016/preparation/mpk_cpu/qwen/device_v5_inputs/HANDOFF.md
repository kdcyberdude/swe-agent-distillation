# Original Task128 input binding

Approved CPU export completed in 0.965s at 676,102,144B aggregate RSS; CUDA tripwire remained armed. No model, full weights or CUDA runtime was loaded. The retained M5 original activation/scales and N64 K128/fullK17408 checkpoint ranges are pinned in the artifact manifest. Checkpoint weight scales are BF16 on disk and promoted exactly to native FP32; both representations are retained.

Independent standard-library audit reread exact checkpoint ranges and verified every exported hash, finite E4M3 domain, positive original scales and exact BF16-to-FP32 scale promotion. FP64 represented-product references have nearest-BF16 maximum-error/RMS floors 0.0081094 and 0.0083519. These are oracle representability checks, not native or candidate device results.

Task128 registration and actual scheduler trace, original dynamic activation quantizer, native control and unchanged full numerical/quality gates remain required before any final configuration claim. No GPU experiment was launched or admitted by this handoff.
