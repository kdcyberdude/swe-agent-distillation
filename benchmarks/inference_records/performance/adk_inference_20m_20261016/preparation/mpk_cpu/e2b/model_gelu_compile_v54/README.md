# Full E2B compile after signed-parameter audit correction

V52 emitted all909 nodes,20,167 tasks and845 events. Its compile audit then
rejected legitimate negative embedding-lookup parameters before invoking nvcc.
The failed receipt and source remain sealed. V54 changes only that parser to
accept signed template parameters and reuses V52's graph, lowerer and generator.
The two full-model integration regressions already pass; no model arithmetic
changes in this build correction.

`prepare.py` snapshots the three unchanged V52 model sources plus the corrected
compiler audit into a new private bundle. Its CPU-only pinned-image run generates
the full graph and compiles the complete ONEPASS worker for SM89 and SM120.
It declares one CPU core,8GiB RAM and240seconds; no GPU is exposed or queried.
Generated symbolic model storage must never run as inference. Real live weights,
native cache export/import and actual model-step checks remain required.
