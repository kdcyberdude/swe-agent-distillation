"""Exact five consumed skips carried into fresh TRAIN49; native restore unchanged."""
import ast
import hashlib
from pathlib import Path
from types import ModuleType

HERE=Path(__file__).resolve().parent
TEMPLATE=HERE/'baseline32k-small-grpo-task40-carry-state-v1.py'
TEMPLATE_SHA='d166f1744898e6b25ee9eb27ccdfdf38e446b934812bb714ac4d3a29e17d4c8b'
CONSUMED=['a3743a9620d509a34bd5fc11dd0f000766e225f2e08286dd460df231ff2062c9',
    'cd59c26d54c701988ad747a032dc8fd1f65c1d8e381d6da7e649d19bcf21aab4',
    '793d4c1657b50478a8235369bdaeafaa638a99d5789c91b910ec45b996742a3e',
    'cc712f64c22bcc7742a8f193f2da81426297646b9996ced121d11a171e7043be',
    '96b1aee87bdeb377c415599683b19e819c7b7fd57393111c833efab4989d58c2']
_MODULE=None

def source():
    raw=TEMPLATE.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=TEMPLATE_SHA:raise ValueError('Literal original carry source changed')
    original=code=raw.decode()
    old="OLD_GROUP = 'a3743a9620d509a34bd5fc11dd0f000766e225f2e08286dd460df231ff2062c9'"
    edits=[('task40','task49'),('task31','task47'),('fastapi_9425','requests_7328'),('rich_3468','fastapi_11355'),
        ('baseline32k-small-grpo-TRAIN31-fullcycle-v4','baseline32k-small-grpo-TRAIN47-fullcycle-v12'),
        ('baseline32k_small_TRAIN31_K6_deadline360_20261011_v3','baseline32k_small_TRAIN47_K6_20261012_v12'),
        (old,"OLD_GROUP = '"+CONSUMED[-1]+"'\nCONSUMED = "+repr(CONSUMED)),
        ('ce9d903445ef8e9be72d350110eb530449b1dac7edc3e6b57763733c462c8c35','b755ac65c1c8ef5e7daa05bb9be36b766c77227aa3e6cca1f74cba133be50dae'),
        ("'consumed_group_sha256': OLD_GROUP, 'adapter_sha256': ADAPTER", "'consumed_group_sha256': OLD_GROUP, 'consumed_groups': CONSUMED, 'adapter_sha256': ADAPTER"),
        ('consumed == [OLD_GROUP]','consumed == CONSUMED')]
    counts=[]
    for before,after in edits:
        count=code.count(before)
        if not count or after in code:raise ValueError('Exact TRAIN49 carry seam changed: '+before)
        counts.append(count);code=code.replace(before,after)
    inverse=code
    for (before,after),count in reversed(list(zip(edits,counts))):
        if inverse.count(after)!=count:raise ValueError('TRAIN49 carry inverse count')
        inverse=inverse.replace(after,before)
    if inverse!=original:raise ValueError('Whole literal native carry inverse failed')
    ast.parse(code);return code

def module():
    global _MODULE
    if _MODULE is None:
        _MODULE=ModuleType('_literal_original_task49_carry');_MODULE.__file__=str(Path(__file__).resolve())
        exec(compile(source(),str(TEMPLATE)+':TRAIN49 exact prior identity','exec'),vars(_MODULE))
    return _MODULE
def prior_binding():return module().prior_binding()
def gate(packet):return module().gate(packet)
def bind(learner,packet):return module().bind(learner,packet)

if __name__=='__main__':print('{"default_off":true,"GPU_Docker_framework_calls":0,"prior_state_restored":false}')
