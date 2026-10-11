"""Emit this held assembly preparation only; no runtime authority or dispatch."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;P='e2b-grpo-native-M2-graph-assembly-resume-20261011-';G='e2b-grpo-native-M2-graph-prep-resume-20261011-'
def ref(path):
    info=path.stat();assert path==path.resolve() and 0<info.st_size<=2**21
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def main():
    path=H/(G+'preparation-v1.json');actor_ref=ref(path);actor=json.loads(path.read_bytes())
    assert actor_ref['sha256']=='9f96eeb20d2e6a0f54fee44db427a74006e247039a85fa38f8543b47c8640136'
    source=dict(actor['source_sha256']);source[str(path)]=actor_ref['sha256'];owned={}
    for name in ('assemble-v1.py','proof-v1.py','proof-v1.json','prepare-v1.py','guide-v1.md'):
        r=ref(H/(P+name));owned[name]=r;source[r['path']]=r['sha256']
    proof=json.loads((H/(P+'proof-v1.json')).read_bytes());assert proof['passed']
    for r in proof['source_pins'].values():
        assert r['path'] not in source or source[r['path']]==r['sha256'];source[r['path']]=r['sha256']
    config=actor['graph_configuration']
    outputs={schedule:{name:str(H/(P+schedule+'-root-'+name+'-v1.json')) for name in ('packet','authority','plan','manifest','result')} for schedule in ('serial','concurrent')}
    row=dict(schema='e2b_native_M2_graph2_root_assembly_preparation_v1',default_off=True,source_proof_passed=True,dispatch_allowed=False,
        actor_source_preparation=actor_ref,actor_source_count=173,actor_plan_source_map='Exactly frozen actor PREP173 plus its selfpin; assembly audit refs belong to root decision/manifest provenance, not extra plan keys',
        owned=owned,source_sha256=source,source_count=len(source),source_proof=owned['proof-v1.json'],graph_configuration=config,
        execution_cohort='native_graph_sizes1_2_passive',outputs=outputs,
        future_root_command=[str(Path('/usr/bin/python3')),str(H/(P+'assemble-v1.py')),'--assemble','--decision','<root decision>','--decision-sha','<SHA>','--cost','<root source-only cost>','--cost-sha','<SHA>','--dispatch','<fresh root dispatch>','--dispatch-sha','<SHA>'],
        root_decision_template=dict(schema='e2b_native_M2_graph2_root_assembly_decision_v1',root_authorized_once=False,assembly_script=owned['assemble-v1.py'],source_preparation=actor_ref,independent_actor_review=None,independent_assembly_review=None,diagnostic_prerequisite=None,request_schedule=None,outputs=outputs,cost=None,fresh_dispatch=None),
        unchanged_actor_envelope=actor['root_plan_skeleton']['budget'],actor_interpreter=actor['queue_proposal']['command'][0],
        remaining_holds=['Independent graph actor and assembly source reviews with exact complete published maps','Real unchanged diagnostic_gate: native M2 pair/q/RNG/commit/cleanup prerequisite','Fresh root decision/cost/current identity/owner/port/lease/interpreter/full source hashing','Actual native graph1/2 startup and two-row replay, fit, compact q/commit/terminal cleanup','Matched graph serial/concurrent performance, numerical, learner/reward and complete K6 quality'],
        actual_authority_issued=False,actual_GPU_calls=0,numerical_qualified=False,performance_qualified=False,whole_cycle_qualified=False)
    target=H/(P+'preparation-v1.json');assert not target.exists();target.write_text(json.dumps(row,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(source_count=len(source),actor_source_count=173,dispatch_allowed=False)))
if __name__=='__main__':main()
