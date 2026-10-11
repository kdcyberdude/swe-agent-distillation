"""Native passive timing lifecycle with an explicit graph1/2 cohort."""
import ast
import hashlib
import json
from pathlib import Path
from types import ModuleType
H=Path(__file__).resolve().parent
P='e2b-grpo-native-M2-graph-prep-resume-20261011-'
OLD=H/'e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-worker-v2.py'
OLD_SHA='ca04a4692693081a549c9772e9672b3845263be245d173d4ebf9cbd05cf3dedc'
GRAPH_CONFIG={'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY','cudagraph_capture_sizes':[1,2],
    'cudagraph_specialize_lora':True,'cudagraph_num_of_warmups':1}

def require(ok,message):
    if not ok:raise ValueError(message)

def original():
    raw=OLD.read_bytes();require(hashlib.sha256(raw).hexdigest()==OLD_SHA,'Frozen exact passive timing worker')
    m=ModuleType('_old_passive_timing');m.__file__=str(OLD)
    exec(compile(raw,str(OLD),'exec'),vars(m));return m

def change(code,pairs):
    before=code
    for a,b in pairs:
        require(code.count(a)==1,'One exact graph-only lifecycle seam: '+a[:60]);code=code.replace(a,b)
    inverse=code
    for a,b in reversed(pairs):inverse=inverse.replace(b,a)
    require(inverse==before,'Whole passive timing inverse retained')
    return code

def actor_command(native,packet):
    argv=native(packet)
    require(argv.count('--enforce-eager')==1 and '--compilation-config' not in argv and
            argv[argv.index('--max-num-seqs')+1]=='6','Original native scheduler/argv preserved')
    argv.remove('--enforce-eager')
    argv.extend(['--compilation-config',json.dumps(GRAPH_CONFIG,separators=(',',':'))])
    return argv

def check_head(fields):
    path=H/'e2b_cycle_runtime_witness_v1.py';code=path.read_text()
    node=next(n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name=='check_realized')
    code=ast.get_source_segment(code,node)
    code=change(code,(("and fields['classic_runner'] and fields['enforce_eager']",
                       "and fields['classic_runner'] and fields['enforce_eager'] is False"),))
    ns=dict(require=require);exec(compile(code,str(path)+':declared_graph2_only','exec'),ns);ns['check_realized'](fields)
    graph=fields['decode_graph']
    require(graph['arm']=='graph' and graph['compilation_mode']==0 and graph['cudagraph_mode']=='FULL_DECODE_ONLY'
        and graph['capture_sizes']==[1,2] and graph['max_capture_size']==2 and graph['specialize_lora'] is True
        and graph['warmups']==1 and graph['max_loras']==1 and graph['specialize_active_lora'] is False
        and graph['breakable']=='0' and graph['estimate_applied']=='1' and graph['startup_observer_restored'] is True,
        'Actual native graph1/2/head/LoRA/capture configuration required')
    calls=graph['startup_observations']
    require(len(calls)==2 and {row['method'] for row in calls}=={'profile_cudagraph_memory','capture_model'}
        and all(row['original_called_once'] is True and type(row['returned_bytes']) is int and row['returned_bytes']>=0 for row in calls)
        and next(row['returned_bytes'] for row in calls if row['method']=='capture_model')>0,
        'Actual native graph startup capture-return witnesses required')
    path=H/(P+'provider-v1.py');provider=ModuleType('_graph_M2_head_provenance');provider.__file__=str(path)
    raw=path.read_bytes();exec(compile(raw,str(path),'exec'),vars(provider))
    original_sha=hashlib.sha256(provider.STARTUP.read_bytes()).hexdigest()
    require(graph['startup_original_source_sha256']==original_sha and
        graph['startup_generated_source_sha256']==hashlib.sha256(provider.startup_source(original_sha).encode()).hexdigest()
        and graph['passive_provider_original_source_sha256']==provider.PASSIVE_SHA
        and graph['passive_provider_generated_source_sha256']==hashlib.sha256(provider.passive_source().encode()).hexdigest()
        and graph['graph_provider_sha256']==hashlib.sha256(raw).hexdigest(),
        'Truthful exact original and generated graph-provider source provenance required')
    return fields

def source():
    old=original();code,before,seams=old.source()
    return change(code,(
        ("PREFIX = 'e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-'",'PREFIX = '+repr(P)),
        ("PREPARATION = HERE/(PREFIX+'preparation-v2.json')","PREPARATION = HERE/(PREFIX+'preparation-v1.json')"),
        ('_current_graphics_gate=owner.current_graphics_gate',
         '_graph_head=_graph_check_head,_current_graphics_gate=owner.current_graphics_gate')))

def namespace():
    old=original();code=source()
    ns=dict(__name__='_passive_graph2_native_M2',__file__=str(Path(__file__).resolve()),_schedule=old.schedule,
            _graph_check_head=check_head)
    exec(compile(code,str(OLD)+':native_graph2_cohort_source_binding','exec'),ns)
    native_actor_command=ns['actor_command'];native_fork=ns['fork_source'];native_screen=ns['m2_screen']
    def fork_source():
        code,seams=native_fork()
        pairs=(("from e2b_cycle_runtime_witness_v1 import check_realized", 'check_realized=_graph_head'),
            ("'E2B_NATIVE_M2_ADMITTED':'1',", "'E2B_NATIVE_M2_ADMITTED':'1','E2B_DECODE_GRAPH_ARM':'graph','VLLM_USE_BREAKABLE_CUDAGRAPH':'0','VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS':'1',"))
        code=change(code,pairs)
        return code,seams+list(pairs)
    def screen(plan,*args):
        require(plan['graph_configuration']==GRAPH_CONFIG and plan['execution_cohort']=='native_graph_sizes1_2_passive',
                'Separately admitted native graph cohort required')
        return native_screen(plan,*args)
    ns.update(actor_command=lambda packet:actor_command(native_actor_command,packet),fork_source=fork_source,m2_screen=screen)
    return ns
if __name__=='__main__':namespace()['main']()
