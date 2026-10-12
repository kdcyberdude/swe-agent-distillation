"""Restore consumed31+40+43+46 exact zero-skip Adam/RNG before fresh TRAIN47."""
import ast
import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType

HERE=Path(__file__).resolve().parent
TEMPLATE=HERE/'baseline32k-small-grpo-task46-carry-state-v1.py'
TEMPLATE_SHA='db14950c846d6a7499cf6075a3c01fe5f0cc08c5c439637ced92a8ea12f43ee5'
_MODULE=None

def source():
    if hashlib.sha256(TEMPLATE.read_bytes()).hexdigest()!=TEMPLATE_SHA:raise ValueError('Frozen original carry changed')
    spec=importlib.util.spec_from_file_location('_task47_carry_basis',TEMPLATE)
    basis=importlib.util.module_from_spec(spec);spec.loader.exec_module(basis)
    original=code=basis.source()
    pairs=[('task46','task47'),('task43','task46'),('requests_7309','requests_7328'),('rich_3675','requests_7309'),
        ('baseline32k-small-grpo-TRAIN43-fullcycle-v8','baseline32k-small-grpo-TRAIN46-fullcycle-v11'),
        ('baseline32k_small_TRAIN43_K6_20261011_v8','baseline32k_small_TRAIN46_K6_20261011_v10'),
        ("OLD_GROUP = '793d4c1657b50478a8235369bdaeafaa638a99d5789c91b910ec45b996742a3e'","OLD_GROUP = 'cc712f64c22bcc7742a8f193f2da81426297646b9996ced121d11a171e7043be'"),
        ("CONSUMED = ['a3743a9620d509a34bd5fc11dd0f000766e225f2e08286dd460df231ff2062c9', 'cd59c26d54c701988ad747a032dc8fd1f65c1d8e381d6da7e649d19bcf21aab4', OLD_GROUP]",
         "CONSUMED = ['a3743a9620d509a34bd5fc11dd0f000766e225f2e08286dd460df231ff2062c9', 'cd59c26d54c701988ad747a032dc8fd1f65c1d8e381d6da7e649d19bcf21aab4', '793d4c1657b50478a8235369bdaeafaa638a99d5789c91b910ec45b996742a3e', OLD_GROUP]"),
        ('ab5c046b707d10b8659e24c8842df80913794f7517f715e63e578352eb3251a3','e78a08437b82c3dd7b58399b1955443f8643dae38f43f1cec9a6bd18f2e22d83')]
    counts=[]
    for before,after in pairs:
        count=code.count(before)
        if not count or after in code:raise ValueError('Task47 carry exact source seam changed: '+before)
        counts.append(count);code=code.replace(before,after)
    inverse=code
    for (before,after),count in reversed(list(zip(pairs,counts))):
        if inverse.count(after)!=count:raise ValueError('Task47 carry inverse count changed')
        inverse=inverse.replace(after,before)
    if inverse!=original:raise ValueError('Whole original native carry inverse failed')
    ast.parse(code);return code

def module():
    global _MODULE
    if _MODULE is None:
        _MODULE=ModuleType('_original_task47_carry');_MODULE.__file__=str(Path(__file__).resolve())
        exec(compile(source(),str(TEMPLATE)+':task47', 'exec'),vars(_MODULE))
    return _MODULE
def prior_binding():return module().prior_binding()
def gate(packet):return module().gate(packet)
def bind(learner,packet):return module().bind(learner,packet)
if __name__=='__main__':print('{"default_off":true,"GPU_Docker_framework_calls":0,"prior_state_restored":false}')
