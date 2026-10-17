"""Actual source-AST/stdlb hook protocol reproduction; no Torch import."""
import ast,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5]
OLD=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_mpk_screen_candidate_v16/numerical/early_observer.py')
NEW=ROOT/'benchmarks/training_perf/mpk_staging/e2b/numerical_capture_v18/early_observer.py'
NATIVE=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py'
class Positions:
    def __getitem__(self,index):return self
class Tag:
    def __init__(self):self.value=None
    def copy_(self,value):self.value=value

def hook(path):
    tree=ast.parse(path.read_text());fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='attention_pre');tag=Tag();seen=[]
    ns={'row':{},'layer':0,'position':tag,'copy':lambda row,key,value:seen.append((key,value))};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns)
    return ns['attention_pre'],tag,seen

def run():
    tree=ast.parse(NATIVE.read_text());calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='self' and n.func.attr=='self_attn']
    if len(calls)!=1 or calls[0].args or not {'positions','hidden_states'}<={k.arg for k in calls[0].keywords}:raise ValueError('actual native keyword invocation changed')
    original,_,_=hook(OLD)
    try:original(None,());original_failed=False
    except IndexError:original_failed=True
    corrected,tag,seen=hook(NEW);positions=Positions();corrected(None,(),{'positions':positions,'hidden_states':object()})
    if not original_failed or tag.value is not positions or seen!=[('positions',positions)]:raise ValueError('keyword correction did not reproduce/fix source failure')
    corrected,tag,seen=hook(NEW);corrected(None,(positions,object()),{})
    if tag.value is not positions or seen!=[('positions',positions)]:raise ValueError('positional call regression')
    newtree=ast.parse(NEW.read_text());registrations=[n for n in ast.walk(newtree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='register_forward_pre_hook' and n.args and isinstance(n.args[0],ast.Name) and n.args[0].id=='attention_pre']
    if len(registrations)!=1 or not any(k.arg=='with_kwargs' and isinstance(k.value,ast.Constant) and k.value.value is True for k in registrations[0].keywords):raise ValueError('actual hook was not registered with kwargs')
    def accepts_stale_position(path):
        take=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='take')
        guard=next(n for n in ast.walk(take) if isinstance(n,ast.If) and any(isinstance(child,ast.Constant) and isinstance(child.value,str) and child.value.startswith('actual native RoPE positions differ') for child in ast.walk(n)))
        try:exec(compile(ast.Module(body=[guard],type_ignores=[]),str(path),'exec'),{'positions':[444,444],'expected_position':445});return True
        except ValueError:return False
    if not accepts_stale_position(OLD) or accepts_stale_position(NEW):raise ValueError('actual position-field guard regression')
    return {'V16_stale_RoPE_data_positions_accepted_despite_expected_tag':True,'V18_stale_RoPE_data_positions_rejected':True,'V16_native_keyword_call_reproduces_IndexError':True,'V18_actual_hook_kwargs_and_positional_fixtures_pass':True,'V18_registration_with_kwargs':True,'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (OLD,NEW,NATIVE)},'scope':'actual AST/PyTorch hook calling protocol only; noTorch/GPU/model run'}
if __name__=='__main__':print(json.dumps(run(),indent=2))
