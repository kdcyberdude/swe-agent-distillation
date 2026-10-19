import json,sys
from pathlib import Path
sys.path.insert(0,'/repo/benchmarks/official_adk')
import fork_worker
runtime=fork_worker.preload()
from google.adk.models.lite_llm import LiteLLMClient
original=LiteLLMClient.acompletion
ROOT=Path('/kaggle/working')
def evaluate(instance,key):
    import pytest
    code=pytest.main(['-q','-p','no:cacheprovider','/repo/benchmarks/tests/test_official_adk_runtime.py',
        '-k','official_evaluator_wiring_and_result_retention or mini_profile_compiles_and_uses_native_adk_tool_loop or adaptive_monitor_hooks_actual_adk_compaction',
        '--basetemp',str(ROOT/'episodes'/key/'pytest')])
    (ROOT/'episodes'/key/'result.json').write_text(json.dumps(dict(pytest_exit_code=int(code)))+'\n')
    assert code==0
fork_worker.serve(ROOT,evaluate,2,90)
assert LiteLLMClient.acompletion is original
(ROOT/'parent_isolation.json').write_text(json.dumps(dict(client_unchanged=True,torch_imported='torch' in sys.modules))+'\n')
