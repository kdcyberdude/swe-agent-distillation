"""Fresh canonical TRAIN47 with earned original reference/empty controls."""
import ast
import hashlib
import json
from pathlib import Path
from types import ModuleType

HERE=Path(__file__).resolve().parent
TEMPLATE=HERE/'baseline32k-small-grpo-task40-binder-v1.py'
TEMPLATE_SHA='cc7ca078057a5a0f8041a4b264392b1d80f49d1ac224ebc7086589708e085ad0'
CONTROL_PROOF=HERE/'baseline32k-small-grpo-task47-controls-source-proof-v2.json'
CONTROL_PROOF_SHA='5989401fc866dabb9212e6a2d1d87c2582d8fd928eed4d157a0ff19c31835f09'
_MODULE=None

def source():
    raw=TEMPLATE.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=TEMPLATE_SHA:raise ValueError('Frozen original binding changed')
    original=code=raw.decode()
    pairs=[('task40','task47'),('TASK40','TASK47'),('TRAIN40','TRAIN47'),('rich_3468','requests_7328'),
        ("['task_number'] == 40","['task_number'] == 47"),
        ('baseline32k-small-grpo-task47-reset-v1/upstream-commit.json','baseline32k-small-grpo-task47-controls-v1/upstream-commit.json'),
        ("RESET = UPSTREAM.with_name('result.json')","RESET = UPSTREAM.with_name('reset.json')"),
        ('baseline32k-small-grpo-task47-grader-v1/result.json','baseline32k-small-grpo-task47-controls-v2/result.json'),
        ("reset['passed'] is True","reset['clean'] is True"),
        ("control['original_semantics_unchanged']","(control['results']['reference']['excluded_tests'] == [])"),
        ('d3463cbf7de5e600c583b7ae4c4e9b69f6a53427e7657b1786503ab329804cd1','47f35331fd2dc1d976eeb2aeff5f8aa376cd005911bf35ce164161931a97d8c9'),
        ('ae15db600976a7999d21653002f338d0761b180c','cbce031327be4f1b4b5fd041ff4dcaa8efa2ce53'),
        ('fcef37bb822199c9cff89a41d390be13771a5076','7dea5aec68f3c6448eda1a5a6153155baeec82ad'),
        ('e703f8c71433f626fa299d710cd3fb9bf8432d75','cb48fc2e913829f3bc174c66988eb42f6f63cade'),
        ('4816f22b0297c34872ee22f03098e718fa6f5eaa65e10811ff8a6424b58a4e2c','7bde599e5112482a1e2e1166f889e5eaad59230590a020ed4faebc758f6a3520'),
        ('084842abdc20442287e4726e7db7bd109f37a9051b0960e9f299ef4e75aaf947','4e536c2625a2e57746d8a6f0582f6a4e296c3d8625336a3ab4a4fc398d73235a'),
        ('0f9af10cc5d8397088b47bec1deb6ba729c0a7761a40c10e9e278694ad16832e','da0ce34dde529e2d846b2c201c40b344dfc7e316dacb006cbf93e971f8edaff2'),
        ('1eec27b7f4accb4aa9f2b1f3eec78ebab31392bd555cbcfa588c15ac832fe7f0','23053e19eff2ed9529bac4279c46522fa9db1bbdac0e4f6463f41de2b6527917')]
    counts=[]
    for before,after in pairs:
        count=code.count(before)
        if not count or after in code:raise ValueError('Task47 exact source seam changed: '+before)
        counts.append(count);code=code.replace(before,after)
    inverse=code
    for (before,after),count in reversed(list(zip(pairs,counts))):
        if inverse.count(after)!=count:raise ValueError('Task47 exact inverse count changed')
        inverse=inverse.replace(after,before)
    if inverse!=original:raise ValueError('Whole original binding inverse failed')
    ast.parse(code);return code

def control_semantics():
    native=module()
    native.require(native.sha(CONTROL_PROOF)==CONTROL_PROOF_SHA,'Actual controls source-inverse proof unchanged')
    proof=json.loads(CONTROL_PROOF.read_text())
    native.require(proof['passed'] and proof['source_inverse_verified'] and proof['constant_routes_only']
        and proof['pytest_cap_only_45_to120'] and proof['earned_reset_reused']
        and all(native.sha(value['path'])==value['sha256'] for value in (proof['immutable_original_source'],proof['new_source'])),
        'Actual original verify source preserved; only bounded resource/route changes')

def module():
    global _MODULE
    if _MODULE is None:
        _MODULE=ModuleType('_original_task47_binding');_MODULE.__file__=str(Path(__file__).resolve())
        exec(compile(source(),str(TEMPLATE)+':task47', 'exec'),vars(_MODULE))
        original_gate=_MODULE.task_gate
        def gate(packet):
            control_semantics()
            _MODULE.require(packet['source_sha256'].get(str(CONTROL_PROOF))==CONTROL_PROOF_SHA,
                'Root task47 closure must include original controls source proof')
            for name in ('immutable_original_source','new_source'):
                value=json.loads(CONTROL_PROOF.read_text())[name]
                _MODULE.require(packet['source_sha256'].get(value['path'])==value['sha256'],'Root original control source closure')
            return original_gate(packet)
        _MODULE.task_gate=gate
    return _MODULE

SOURCE=module().SOURCE
UPSTREAM=module().UPSTREAM
def create_entry():return module().create_entry()
def task_gate(packet):return module().task_gate(packet)
def module_source():return module().module_source()
def verify_snapshot_reset(*args,**kwargs):return module().verify_snapshot_reset(*args,**kwargs)
def bind_runner(runner):return module().bind_runner(runner)
def classify(**kwargs):control_semantics();return module().classify(**kwargs)
def source_links(run_dir):control_semantics();return module().source_links(run_dir)

if __name__=='__main__':print('{"default_off":true,"GPU_Docker_framework_calls":0,"actor_outcomes":0}')
