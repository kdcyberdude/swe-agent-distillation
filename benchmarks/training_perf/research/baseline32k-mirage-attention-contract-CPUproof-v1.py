"""Exercise only pinned attention graph-builder source with scalar metadata stubs."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import types

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "benchmarks/results/training_perf/baseline32k-mirage-source-review-v1"


class TensorMetadata:
    def __init__(self, *dims):
        self.dims = dims
        self.num_dims = len(dims)

    def dim(self, index):
        return self.dims[index]


class GraphMetadata:
    def __init__(self, *args):
        self.registrations = []

    def new_input(self, *args):
        pass

    def customized(self, *args):
        pass

    def register_task(self, graph, name, params):
        self.registrations.append((name, params))


def main():
    os.sched_setaffinity(0, {43})
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    frontend = BASE / "python/mirage/mpk/persistent_kernel.py"
    codegen = BASE / "src/kernel/task_register.cc"
    tree = ast.parse(frontend.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PersistentKernel")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "paged_attention_layer")
    namespace = {"DTensor": TensorMetadata, "TBGraph": GraphMetadata, "CyTBGraph": GraphMetadata,
                 "_page_stride_rows": lambda *caches: 16}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(frontend), "exec"), namespace)
    ctext = codegen.read_text()
    start = ctext.index("int TaskRegister::register_paged_attention_task(")
    end = ctext.index("int TaskRegister::register_single_batch_extend_attention_task", start)
    generic = ctext[start:end]
    assert "assert(params.size() == 10);" in generic
    assert "int group_id = params[8];" in generic and "int page_stride_rows = params[9];" in generic
    results = []
    for cc in (89, 120, 100):
        for D, KV, R, window in ((256, 16, 256, 1024), (512, 4, 128, 0), (256, 1, 256, 0)):
            graph = GraphMetadata()
            obj = types.SimpleNamespace(target_cc=cc, max_num_pages=2048, max_num_batched_requests=2,
                                        max_seq_length=32768, max_tokens_per_request=2, kn_graph=graph,
                                        _resolve_kv_block_size=lambda *args, **kwargs: 16)
            inputs = [TensorMetadata(2, (32 + 2 * KV) * D), TensorMetadata(2048, 16, KV, D),
                      TensorMetadata(2048, 16, KV, D), TensorMetadata(D), TensorMetadata(D),
                      TensorMetadata(32768, R), TensorMetadata(32768, R), TensorMetadata(2, 32 * D)]
            try:
                namespace[fn.name](obj, *inputs, grid_dim=(2, KV, 1), block_dim=(128, 1, 1),
                                   rotary_dim=128 if D == 512 else 0, window_size=window)
            except AssertionError as exc:
                assert cc in (89, 120) and window > 0
                results.append({"cc": cc, "D": D, "window": window, "original_builder": "rejects sliding window",
                                "message": str(exc), "GPU_execution": False})
            else:
                name, params = graph.registrations[0]
                row = {"cc": cc, "D": D, "window": window, "registered_task": name,
                       "Python_params": params, "GPU_execution": False}
                if cc in (89, 120):
                    row.update(generic_CPP_requires_count=10, generic_count_matches=len(params) == 10,
                               generic_CPP_group_id=params[8] if len(params) > 8 else "out-of-bounds if assertions disabled",
                               actual_group_id_argument=0)
                    assert (len(params) != 10) or params[8] != 0
                results.append(row)
    assert not any(n.startswith(("torch", "triton", "mirage")) for n in sys.modules)
    print(json.dumps({"schema": "baseline32k_mirage_attention_contract_CPUproof_v1", "status": "PASS_FINDING_UNSUPPORTED",
                      "source_pins": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in (frontend, codegen)}, "cases": results,
                      "stubs": "Tensor dimensions, no-op task graph, packed page stride16; original builder source executes unchanged",
                      "decision": "Do not run stock full-model SM89/SM120 MPK attention; parameters/window/native Gemma4 contract require separate implementation and operation qualification",
                      "framework_imports": False, "GPU_execution": False, "cpu_affinity": [43]}, indent=2))


if __name__ == "__main__":
    main()
