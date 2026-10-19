# Coordinator integration/build recipe

Do not run against live Mirage. The combined patch supersedes wave2 primitives;
apply `gemma4_decode_tasks_v3.patch` once against the pinned checkout bytes. Apply
hardware attention+owner127 combined patch separately; task registry is
122norm/123RoPE/124attention/125elementwise/126QAT/127KVstore. Both patches edit
shared registration files: integrate hunks in one isolated versioned source tree
and retain the resulting source SHA manifest, rather than mutating any pin.

First cheap host syntax checks, after source integration, using actual headers:

```
/usr/bin/g++ -fsyntax-only -std=c++17 -DMIRAGE_BACKEND_USE_CUDA \
 -I STAGE/include -I ORIGINAL/build \
 -I /usr/local/cuda-13/targets/x86_64-linux/include \
 -I /usr/local/cuda-13/targets/x86_64-linux/include/cccl \
 -I ORIGINAL/deps/cutlass/include -I ORIGINAL/deps/json/include \
 STAGE/src/kernel/task_register.cc
```

Repeat for `STAGE/src/kernel/graph.cc`. This is syntax-only validation, not rebuilt
registration or executable graph evidence. CMake cache original flags additionally
include CUTLASS tools/util, z3/include, abstract_subexpr/release and
formal_verifier/release when needed. Keep stage include before original include.

For a genuine rebuilt stage, reuse closed source/dependency copies with their
original hashes, configure an independent build directory and use
`cmake --build STAGE/build --target mirage_runtime --parallel 1`. Preserve exact
existing CMake options rather than importing stale cache paths. Rebuild/link the
Cython extension into stage/python, ensure runtime .so and imported .so resolve
inside that stage, and hash the resulting extension. Never overwrite the original
extension. The primary coordinator owns this potentially heavy build admission.

After actual registrar linking, `prepare_chain_cpu.py --stage STAGE --target 89
--output ART/new_chain89` constructs real metadata-only DTensors with original
E2B dimensions and calls the actual KNGraph.generate_task_graph API. It blocks
CUDA queries, bypasses only the hardware-querying PersistentKernel constructor,
and never calls its compile()/load()/init/launch methods. It emits a four-operation
norm → gate/up projection → GELU(tanh)*up → down projection chain plus genuine
scheduler code and taskgraph. Symbolic tensors hold no weight bytes and are not
inference evidence. Target120 can reuse registration with explicit target compile.

Compile generated chain.cu CPU-only using the exact persistent-runtime flags and
stage headers, explicit sm89/sm120, Python/CUDA includes and all original runtime
macros. A bare callback object file is weaker evidence than this generated
scheduler translation unit; retain both distinctly. No GPU screen until primary
reviews immutable inputs/stage/exact command and unchanged numerical gates.
