One rank0 failed V4 partial trace was read once, hashed and preserved. The 67,116,276-byte file exceeds the native 64MiB limit by 7,412 bytes; SHA-256 is `efc21c704fddddb3ba02fe8810f6b3b6d7cc3b628b42337cdbe9027a8a4f90e9`. C0 remains exit1. Its queue reason `completed` describes lifecycle completion, not success.

The stream contains 160,433 complete event objects totaling 66,463,851 original encoded bytes, followed by a malformed/incomplete tail with no closing trace array. Category percentages below cover those complete objects only.

| Category | Events | Encoded bytes | Share |
|---|---:|---:|---:|
| kernel | 30,924 | 40,841,622 | 61.449% |
| ac2g | 77,388 | 11,602,184 | 17.456% |
| cuda_runtime | 39,788 | 10,257,794 | 15.434% |
| cuda_driver | 4,160 | 1,058,053 | 1.592% |
| user_annotation | 5,576 | 1,645,980 | 2.477% |
| gpu_memcpy | 1,737 | 760,596 | 1.144% |
| cuda_sync | 736 | 267,092 | 0.402% |
| gpu_memset | 44 | 18,212 | 0.027% |
| overhead | 9 | 1,424 | 0.0021% |

Kernels, flow records and CUDA runtime/driver calls account for 95.931% of complete-event bytes. Kernel objects average 1,320.71 bytes; kernel names average 397.87 characters and reach 974. CPU annotations and overhead together contribute 2.479%. These measurements favor a larger explicit export bound while retaining required causal categories. Removing annotations or overhead cannot demonstrate that the full trace would fit. The complete size and missing tail volume remain unknown; this prefix does not certify a particular replacement cap.

CPU annotations occur before the serialized device event block. The parsed prefix contains no GPU annotation objects, which does not establish their absence from the missing tail. Byte order is serialization order, with no execution chronology, full-update attribution, CUDA correlation or inferred MFU claim.

All six tiny-calibration ledgers report producer PASS; their trace bytes were not read. Source/runtime closure and performance, numerical, fit and quality qualification remain held because C0 failed. This size screen cannot serve as decoder/runtime support.

The sole raw pass used CPU45, one math thread, 0.7928 s and 20,684 KiB peak RSS. It read 67,116,276 raw bytes plus 507,336 source/metadata bytes, within the declared oneGiB/60s/80MiB budget. Input inode/size/mtime remained exact. No framework, GPU, other trace, archive, tensor payload, queue operation or producer-file mutation occurred. Fragmented UTF8 and truncated-tail parser controls passed before the raw pass.
