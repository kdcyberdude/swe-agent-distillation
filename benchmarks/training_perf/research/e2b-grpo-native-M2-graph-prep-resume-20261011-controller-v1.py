"""Original passive request/q/seed/commit checks plus actual native graph replay."""
import hashlib
from pathlib import Path
from types import ModuleType
HERE=Path(__file__).resolve().parent
P='e2b-grpo-native-M2-graph-prep-resume-20261011-'
OLD=HERE/'e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-controller-v1.py'
OLD_SHA='fb12c6c06e82df9b187f7a98aaef0f52d28b43cbc8f49bf75862a00657845911'

def namespace():
    raw=OLD.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=OLD_SHA:raise ValueError('Exact passive controller')
    before="PREFIX='e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-'"
    after='PREFIX='+repr(P)
    code=raw.decode()
    if code.count(before)!=1:raise ValueError('Unique provenance-only controller seam')
    changed=code.replace(before,after)
    assert changed.replace(after,before)==code
    ns=dict(__name__='_graph_M2_passive_controller',__file__=str(Path(__file__).resolve()))
    exec(compile(changed,str(OLD)+':native_graph_provider_provenance_only','exec'),ns)
    return ns

def provider():
    path=HERE/(P+'provider-v1.py');m=ModuleType('_native_graph_M2_provider');m.__file__=str(path)
    exec(compile(path.read_bytes(),str(path),'exec'),vars(m));return m

def operands():return namespace()['operands']()
def specs(*args):return namespace()['specs'](*args)
def diagnostic_gate(*args):return namespace()['diagnostic_gate'](*args)
def verify(witness,*args):
    result=namespace()['verify'](witness,*args)
    actual=provider().graph_gate(witness)
    return {**result,'actual_two_row_graph_replay':actual,'native_graph_replay_verified':True,
            'graph_arithmetic_qualified':False,'performance_comparable':False}
if __name__=='__main__':print('DEFAULT_OFF_NATIVE_GRAPH_M2')
