"""Inspect the unchanged CPU preload's tokenizer state; no completion request."""
import inspect
import json
from pathlib import Path
import sys
import time
from fork_worker import preload

start=time.process_time();runtime=preload()
was_loaded='tiktoken.registry' in sys.modules
import tiktoken.registry
from google.adk.models.lite_llm import LiteLlm,LiteLLMClient
print(json.dumps(dict(preload_CPU_seconds=time.process_time()-start,
    tiktoken_registry_preloaded=was_loaded,loaded_encodings=list(tiktoken.registry.ENCODINGS),
    torch_imported='torch' in sys.modules,threads=len(list(Path('/proc/self/task').iterdir())),
    status_memory=[s for s in Path('/proc/self/status').read_text().splitlines() if s.startswith(('VmRSS:','VmHWM:'))],
    token_methods=[name for name in dir(LiteLlm) if 'token' in name.lower()])))
if hasattr(LiteLlm,'count_tokens'):print(inspect.getsource(LiteLlm.count_tokens))
print(inspect.getsource(LiteLLMClient.acompletion))
