Task132 native ordered FP32 fragment reducer is CPU-ready. Six stdlib tests and stage5 patch apply-check passed; three representative entries compile on SM89/SM120 with no shared memory, barriers, stack or spills. Compiler receipts include exact commands, source/native pins, stdout/stderr and object hashes. No GPU execution occurred.

The concrete DAG preserves native reversed stripe order and native C_tmp holes. Missing native CTA compute and BF16 epilogue cause lowering to fail explicitly. No full projection/model or numerical qualification is claimed. The original layer35 BF16-floor failure and all frozen gates remain unchanged.

Next: actual 128-thread native Marlin CTA extraction, then original epilogue, while explicitly rejecting selected256 variants until implemented.
