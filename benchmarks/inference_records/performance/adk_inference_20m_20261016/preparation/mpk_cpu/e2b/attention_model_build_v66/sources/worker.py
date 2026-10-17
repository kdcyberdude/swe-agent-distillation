"""Recompile a retained complete graph, without creating model storage or CUDA."""
from pathlib import Path
import shutil
from types import SimpleNamespace
from compile_full import compile_worker

ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
output=ART/'e2b_attention_model_CPU_v66/generated'
output.mkdir(exist_ok=False)
for name in ('full_e2b.cu','full_e2b_task_graph.json'):
    shutil.copyfile(ART/'e2b_model_gelu_CPU_v54/generated'/name,output/name)
compile_worker(SimpleNamespace(_gemma4_compiled_gelu=True),output,ART/'attention_runtime_v66/source')
