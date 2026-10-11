"""Default-off root graph2 cohort assembly; no authority or actor dispatch."""
import copy
import hashlib
from pathlib import Path
from types import ModuleType
H=Path(__file__).resolve().parent
P='e2b-grpo-native-M2-graph-assembly-resume-20261011-'
GRAPH='e2b-grpo-native-M2-graph-prep-resume-20261011-'
OLD=H/'e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-assemble-v2.py'
OLD_SHA='8d66b4e33e3f10dc73e7d8cc574fa8e40aa83f7729f77ae26f7c70889dbe2f23'
GRAPH_CONFIG={'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY','cudagraph_capture_sizes':[1,2],
              'cudagraph_specialize_lora':True,'cudagraph_num_of_warmups':1}
GRAPH_PREP_SHA='9f96eeb20d2e6a0f54fee44db427a74006e247039a85fa38f8543b47c8640136'

def require(ok,message):
    if not ok:raise ValueError(message)

def original():
    raw=OLD.read_bytes();require(hashlib.sha256(raw).hexdigest()==OLD_SHA,'Exact frozen eager passive assembly')
    m=ModuleType('_eager_passive_assembly');m.__file__=str(OLD)
    exec(compile(raw,str(OLD),'exec'),vars(m));return m

def controller():
    path=H/(GRAPH+'controller-v1.py');raw=path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()=='71c7797e08441aa9244a6d2093137cf1f017e4de83df5ad5bf978f1c5fa750e8','Frozen graph2 controller')
    m=ModuleType('_graph2_diagnostic_controller');m.__file__=str(path)
    exec(compile(raw,str(path),'exec'),vars(m));return m

def passive_template(prep,dispatch,context):
    require(prep['observer_mode']=='passive_host_metadata' and dispatch['request_schedule'] in ('serial','concurrent'),
            'Separate root-admitted passive schedule')
    controller().diagnostic_gate(context['diagnostic_qualification'],dispatch['diagnostic_prerequisite'],context['diagnostic_readout'])
    changed=copy.deepcopy(prep)
    changed['root_plan_skeleton'].update(diagnostic_prerequisite=dispatch['diagnostic_prerequisite'],request_schedule=dispatch['request_schedule'])
    changed['current_root_authority_skeleton'].update(native_M2_diagnostic_prerequisite=dispatch['diagnostic_prerequisite'])
    return changed

def output_paths(schedule):
    require(schedule in ('serial','concurrent'),'Exact literal graph2 output cohort')
    return {name:str(H/(P+schedule+'-root-'+name+'-v1.json')) for name in ('packet','authority','plan','manifest','result')}

def worker_binding(products):
    plan=products['plan'];manifest=products['manifest'];path=str(H/(GRAPH+'worker-v1.py'))
    require(plan['graph_configuration']==GRAPH_CONFIG and plan['execution_cohort']=='native_graph_sizes1_2_passive'
        and manifest['command'][1]==path and path in manifest['source_sha256'],
        'Exact separately admitted graph2 configuration, native cohort and frozen worker')
    schedule=plan['request_schedule'];require(schedule in ('serial','concurrent'),'Exact named graph2 schedule')
    manifest['label']='e2b_grpo_original_K6_native_graph2_'+schedule+'_resume_20261011_gpu0_v1'

def source():
    before=original().source()[0];after=before
    seams=[("PREFIX='e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-'","PREFIX="+repr(GRAPH)),
        ("PREP_PATH=HERE/(PREFIX+'preparation-v2.json')","PREP_PATH=HERE/(PREFIX+'preparation-v1.json')"),
        ('e2b-grpo-native-M2-passive-root-resume-20261011-',P+'unselected-root-'),
        ("products['plan']['graph_configuration'] is None", "products['plan']['graph_configuration'] == GRAPH_CONFIG and products['plan']['execution_cohort'] == 'native_graph_sizes1_2_passive'"),
        ('Exact independent native eager cohort, original two requests and bounded lifecycle','Exact independent native graph2 cohort, original two requests and bounded lifecycle'),
        ('Two unchanged original K6 first ACTING bodies/seeds in native eager M2; actual row1 q/RNG/commits/fit/cleanup required; no graph1 gain, full-cycle or quality promotion',
         'Two unchanged original K6 first ACTING bodies/seeds in native graph2 M2; actual row1 graph replay/q/RNG/commits/fit/cleanup required; no graph1 gain, full-cycle or quality promotion'),
        ('e2b_native_M2_passive_root_assembly_decision_v1','e2b_native_M2_graph2_root_assembly_decision_v1'),
        ('e2b_native_M2_passive_root_assembly_result_v1','e2b_native_M2_graph2_root_assembly_result_v1')]
    seams += [(name+'-v2.json',name+'-v1.json') for name in ('packet','authority','plan','manifest','result')]
    for a,b in seams:
        require(after.count(a)==1,'One graph2 authority seam: '+a[:80]);after=after.replace(a,b,1)
    restored=after
    for a,b in reversed(seams):restored=restored.replace(b,a,1)
    require(restored==before,'Whole eager authority inverse except exact graph cohort and owned names/provenance')
    return after,before,seams

def namespace():
    raw=(H/(GRAPH+'preparation-v1.json')).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==GRAPH_PREP_SHA,'Exact frozen graph2 actor preparation')
    code,_,_=source()
    ns=dict(__name__='_graph2_root_constructor',__file__=str(Path(__file__).resolve()),
        _passive_template=passive_template,_worker_binding=worker_binding,_output_paths=output_paths,GRAPH_CONFIG=GRAPH_CONFIG)
    exec(compile(code,str(OLD)+':graph2-authority-only','exec'),ns);return ns

if __name__=='__main__':namespace()['main']()
