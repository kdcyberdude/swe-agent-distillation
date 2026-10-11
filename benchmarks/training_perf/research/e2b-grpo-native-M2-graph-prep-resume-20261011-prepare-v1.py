"""Held graph2 source cohort; fresh root constructor/authority still required."""
import copy
import hashlib
import json
from pathlib import Path
H=Path(__file__).resolve().parent
P='e2b-grpo-native-M2-graph-prep-resume-20261011-'
OLD=H/'e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-preparation-v2.json'
OLD_SHA='26f405797e41307309d12452ccc562eefef50b7c4366ef6943249bd5dc470538'

def pin(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def build():
    raw=OLD.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=OLD_SHA:raise ValueError('Exact passive timing source preparation')
    old=json.loads(raw);prep=copy.deepcopy(old)
    owned={name:pin(H/(P+name)) for name in ('provider-v1.py','runtime-v1.py','worker-v1.py','controller-v1.py','prepare-v1.py','proof-v1.py','guide-v1.md')}
    source={**old['source_sha256'],str(OLD):OLD_SHA,**{v['path']:v['sha256'] for v in owned.values()}}
    critical=[H/'e2b_decode_graph_actor_runtime_v2_resume_20261008.py',H/'e2b_decode_graph_actor_worker_v2_resume_20261008.py',
        H/'e2b_cycle_runtime_witness_v1.py',H.parents[2]/'benchmarks/.venv/lib/python3.12/site-packages/vllm/compilation/cuda_graph.py']
    critical_pins={str(path):pin(path) for path in critical}
    # Native sources must already be represented by retained preparation; newly explicit primary graph source is pinned.
    for path,ref in critical_pins.items():
        if path in source and source[path]!=ref['sha256']:raise ValueError('Retained native graph source changed')
        source[path]=ref['sha256']
    graph_config={'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY','cudagraph_capture_sizes':[1,2],
        'cudagraph_specialize_lora':True,'cudagraph_num_of_warmups':1}
    prep.update(schema='e2b_native_M2_passive_graph2_source_preparation_v1',status='HELD_INDEPENDENT_REVIEW_AND_ROOT_GRAPH_COHORT_ASSEMBLY_REQUIRED',
        owned=owned,critical_native_graph_pins=critical_pins,source_sha256=source,source_count=len(source),
        graph_configuration=graph_config,execution_cohort='native_graph_sizes1_2_passive',
        actual_graph_replay_earned=False,actual_M2_graph_replay_earned=False,graph_arithmetic_qualified=False,
        actual_root_assembly=None,dispatch_allowed=False,performance_qualified=False,quality_qualified=False,whole_cycle=False,
        source_only_cost=dict(CPU=45,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_bytes=2**30,wall_seconds=120,
            source_bytes_max=32*2**20,actual_framework_GPU_payload_archive_network_service_queue_actions=0),
        graph_cohort_contract=dict(native_sampler_and_row_seeds='Identical passive M2 native forward, generators and original asynchronous token commit/discard',
            startup='Original profile_cudagraph_memory/capture_model hooks, restored before requests; sizes1/2 only',
            native_replay='Actual cached CUDAGraphWrapper branch plus exact CUDAGraph.replay and host forward descriptor joins',
            CPU_observation='No tensor addresses, clones, hashes, full vocabulary copies, extra item/bool or generator byte snapshots',
            request_pair='Exactly original K6 indices0/1 first ACTING bodies/seeds; native max_num_seqs6/context/head/adapter/caps retained',
            measurements='Same monotonic pair/per-request interval; graph serial/concurrent matched scope only, no eager/B1 diagnostic gain'),
        remaining_gates=['independent source/namespace/replay-hook review',
            'minimal root assembly graph cohort successor: existing eager constructor explicitly requires graph_configuration=None',
            'fresh root authority/owner/lease/cost and exact current source map plus PREP selfpin',
            'separate root-admitted unchanged native M2 diagnostic qualification reference',
            'actual graph sizes1/2 startup/capture/fit/native head and native replay including row1',
            'actual original compact q/RNG/commit/terminal cleanup; graph arithmetic and whole-cycle/quality held'])
    prep['root_plan_skeleton'].update(graph_configuration=graph_config,execution_cohort='native_graph_sizes1_2_passive')
    prep['queue_proposal']['command'][1]=str(H/(P+'worker-v1.py'))
    prep['queue_proposal']['label']='<fresh separately root-admitted graph2 serial or concurrent label>'
    prep['root_assembly_template']={'status':'HELD_GRAPH_COHORT_CONSTRUCTOR_NOT_IMPLEMENTED',
        'minimal_changes':['graph_configuration None -> exact graph sizes1/2 dict with explicit new cohort',
            'fresh owned packet/authority/plan/manifest/result paths','exact new source map/PREP and review pins'],
        'inherited_provider':str(H/'e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-assemble-v2.py')}
    return prep
if __name__=='__main__':raise SystemExit('Default off; source build() only')
