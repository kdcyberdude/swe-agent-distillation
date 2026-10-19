"""Actual native allocator/callback ledger plus unchanged ADK client return identity."""
import ast
import asyncio
import contextlib
import hashlib
import inspect
import io
import json
from pathlib import Path
from types import SimpleNamespace as S
import time

source=Path('/pairs_probe.py').read_text()
before='from inference_31b_mtp4_decode_pairs import DecodePairsScheduler,MODE,STEPS'
after='from inference_31b_progress_scheduler import ProgressObservedScheduler as DecodePairsScheduler\nfrom inference_31b_mtp4_decode_pairs import MODE,STEPS'
assert source.count(before)==1;source=source.replace(before,after)
source=source.replace("f'pairCPU{i}'","f'pairCPU_{kind}_{i}'")
insert='''NATIVE_UPDATE=AsyncScheduler.update_from_output
NATIVE_OWNED='update_from_output' in AsyncScheduler.__dict__
NATIVE_RETURNS=[]
def native_update(self,*args,**kwargs):
    result=NATIVE_UPDATE(self,*args,**kwargs);NATIVE_RETURNS.append(result);return result
AsyncScheduler.update_from_output=native_update
reports = {}'''
assert source.count('reports = {}')==1;source=source.replace('reports = {}',insert)
before='for tick,scheduled,result in due: scheduler.update_from_output(scheduled,result)'
after='for tick,scheduled,result in due:\n            observed=scheduler.update_from_output(scheduled,result)\n            assert observed is NATIVE_RETURNS[-1]'
assert source.count(before)==1;source=source.replace(before,after)
namespace={}
with contextlib.redirect_stdout(io.StringIO()):exec(compile(source,'/pairs_probe.py','exec'),namespace)
AsyncScheduler=namespace['AsyncScheduler']
if namespace['NATIVE_OWNED']:AsyncScheduler.update_from_output=namespace['NATIVE_UPDATE']
else:delattr(AsyncScheduler,'update_from_output')
from inference_adk_flops import coefficients,request_flops
from inference_31b_step_work import reconstruct,bounds
from inference_31b_progress_runtime import patch

ledger=coefficients(json.loads(Path('/target/config.json').read_text()))
replies={}
for kind in ('pairs','pairs_mixed','pairs12'):
    for index in range(12 if kind=='pairs12' else 6):
        prompt=8193 if kind=='pairs_mixed' and index==0 else 32
        replies[f'pairCPU_{kind}_{index}']=dict(prompt_tokens=prompt,generated_tokens=64,
            before_ns=0,after_ns=10**30,token_ids=[42]*64)
events=list(map(json.loads,Path('/kaggle/working/mfu_step_progress.jsonl').read_text().splitlines()))
entries=reconstruct(ledger,events,replies);work=bounds(entries,0,10**30)
expected=sum(request_flops(ledger,row['prompt_tokens'],0,64)['total'] for row in replies.values())
assert work['useful_FLOPs_lower']==work['useful_FLOPs_upper_completed_API']==expected
assert work['credited_prefill_tokens']==sum(row['prompt_tokens'] for row in replies.values())
assert work['credited_decode_queries']==24*63
scheduler=namespace['scheduler']
original=AsyncScheduler.update_from_output;owned='update_from_output' in AsyncScheduler.__dict__
class OriginalFailure(Exception):pass

def failed(*args,**kwargs):raise OriginalFailure('Native callback failure')
AsyncScheduler.update_from_output=failed
try:
    try:scheduler.update_from_output(S(num_scheduled_tokens={}),None)
    except OriginalFailure:pass
    else:raise AssertionError('Native callback failure swallowed')
finally:
    if owned:AsyncScheduler.update_from_output=original
    else:delattr(AsyncScheduler,'update_from_output')

# Execute the private frozen runtime's actual budget guard against the
# installed ADK/LiteLLM types, replacing only the external request boundary.
import sys
from types import ModuleType
class LiteLLMClient:
    async def acompletion(self,**kwargs):raise AssertionError('External CPU request')
for name in ('google','google.adk','google.adk.models','google.adk.models.lite_llm'):
    if name not in sys.modules:sys.modules[name]=ModuleType(name)
sys.modules['google.adk.models.lite_llm'].LiteLLMClient=LiteLLMClient
usage=dict(prompt_tokens=5,completion_tokens=4,total_tokens=9)
response=S(id='chatcmpl-CPU-native-id',usage=S(model_dump=lambda **kwargs:usage))
seen=[];logs=[];original=LiteLLMClient.acompletion
async def boundary(self,*,model,messages,tools,**kwargs):
    seen.append((self,model,messages,tools,kwargs));return response
LiteLLMClient.acompletion=boundary
raw=Path('/runtime_original.py').read_text();changed=patch(raw);tree=ast.parse(changed)
function,=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='guard_output_budget']
module=ast.Module(body=[function],type_ignores=[])
ns=dict(time=time,asyncio=asyncio,tokenize_completion=lambda *args:5,
    append=lambda path,row:logs.append((str(path),row)))
exec(compile(ast.fix_missing_locations(module),'<private-runtime-budget-guard>','exec'),ns)
client=object();messages=[dict(role='user',content='CPU')];tools=[];kwargs=dict(max_tokens=64,temperature=.3,top_p=.9,seed=42)
try:
    ns['guard_output_budget'](Path('/tmp/episode'),32768,enforce=False)
    observed=asyncio.run(LiteLLMClient.acompletion(client,model='cpu_model',messages=messages,tools=tools,**kwargs))
    assert observed is response
    assert len(seen)==1 and seen[0][0] is client and seen[0][2] is messages and seen[0][3] is tools
    assert seen[0][4]==kwargs
    finish,=[row for path,row in logs if row['type']=='finish']
    assert finish['response_id']==response.id and finish['usage']==response.usage.model_dump(mode='json')
finally:LiteLLMClient.acompletion=original
assert not namespace['torch'].cuda.is_initialized()
print(json.dumps(dict(passed=True,CPU_only=True,GPU_devices=0,model_startups=0,
    actual_native_allocator_and_six_step_callbacks=True,original_callback_return_identity_and_failures_preserved=True,
    all24_virtual_API_token_sequences_conserved=True,credited_prompt_tokens=work['credited_prefill_tokens'],
    credited_decode_queries_excluding_first=work['credited_decode_queries'],original_integer_FLOP_ledger_conserved=True,
    frozen_ADK_guard_stubbed_boundary_identity=True,only_extra_runtime_field='response_id',
    native_update_from_output_source_sha256=hashlib.sha256(inspect.getsource(namespace['NATIVE_UPDATE']).encode()).hexdigest(),
    frozen_runtime_source_sha256=hashlib.sha256(raw.encode()).hexdigest(),
    private_runtime_source_sha256=hashlib.sha256(changed.encode()).hexdigest(),
    scope='CPU virtual outputs through original native callbacks, plus frozen ADK guard/client-class boundary stubs (google.adk is absent from the serving Python environment). No GPU/model arithmetic, sampling quality, actual actor ID association, timing overhead or MFU qualification. Physical completion causality still requires the unchanged native last-rank/engine path and actual recorded API/scheduler correspondence in a bounded model screen.')))
