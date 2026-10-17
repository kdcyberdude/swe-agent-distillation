import ast,hashlib,json,sys
from pathlib import Path
from inventory import audit
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
PREP=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/review/e2b_cuda_graph_observation_v28'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
records=audit()
sources={}
base=ROOT/'benchmarks/.venv/lib/python3.12/site-packages'
for rel in ['torch/version.py','torch/cuda/graphs.py','torch/_inductor/codecache.py','torch/_inductor/output_code.py','torch/_inductor/async_compile.py','torch/_inductor/runtime/triton_heuristics.py','vllm/_version.py','vllm/compilation/cuda_graph.py','vllm/compilation/compiler_interface.py']:
 p=base/rel;sources[str(p)]=sha(p)
receipt=dict(status='CPU_READY_SOURCE_INTERFACES_ONLY_NOT_INSTALLED_OR_GPU_ADMITTED',source_files={str(p):sha(p) for p in sorted(HERE.iterdir()) if p.is_file()},native_sources=sources,cached_wrappers=records,actual_loaded_B1_layer_binding=False,copy_backend_implemented=False,all_eight_complete_boundary_contracts_available=False,Torch_imported=False,CUDA_calls=0,GPU_executed=False,actual_tests='10 stdlib tests; see tests.stdout',original335_recertified=False,host_cuda_headers='13.2, not pinned13.0',remaining=['actual loaded callable/kernel/args/weight/layer/epoch proof','owned preallocated same-stream capture copy backend with replay gating','fresh335 original native recertification','fused norm/RoPE inputs unavailable at Python boundary'])
PREP.mkdir(parents=True,exist_ok=True);(PREP/'handoff.json').write_text(json.dumps(receipt,indent=2)+'\n');(PREP/'HANDOFF.md').write_text((HERE/'HANDOFF.md').read_text())
print(PREP/'handoff.json')
