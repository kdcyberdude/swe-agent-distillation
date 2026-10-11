"""Default-off graph1/2 successor of the exact passive metadata lifecycle."""
import ast,hashlib,json,os,resource,time
from datetime import datetime,timezone
from pathlib import Path
from types import ModuleType
H=Path(__file__).resolve().parent
OUT='e2b-grpo-native-M2-graph-readout-resume-20261011-'
GRAPH='e2b-grpo-native-M2-graph-prep-resume-20261011-'
ASSEMBLY='e2b-grpo-native-M2-graph-assembly-resume-20261011-'
REVIEW='e2b-grpo-native-M2-graph-root-review-resume-20261011-'
PASSIVE=H/'e2b-grpo-native-M2-passive-readout-resume-20261011-reader-v1.py'
PASSIVE_SHA='2bf7896c5afb03b0918029bd2c6d0c8d27f94af73221dcb30620c1cca5276665'
PREP_SHA='9f96eeb20d2e6a0f54fee44db427a74006e247039a85fa38f8543b47c8640136'
PROVIDER_SHA='64ef161b85dfb31129a8be797823c36483ba4c1c4d52b44fc31a40984ee38978'
PINS={GRAPH+'worker-v1.py':'4e130b3c3ed31e32b1a8edfbf44d18188d5098c5b9dc86624536d0ec5527bf71',
 GRAPH+'controller-v1.py':'71c7797e08441aa9244a6d2093137cf1f017e4de83df5ad5bf978f1c5fa750e8',
 GRAPH+'provider-v1.py':PROVIDER_SHA,
 REVIEW+'actor-review-v1.json':'566329e742cf0b9031e8adaec8de7ea8db1fbadbff2b5b3c8369664990f8ee6e',
 REVIEW+'assembly-review-v1.json':'80935858d4b3ba27d7dc6e856d627c9b7df591472e67b2066ea5c8a29354de3d'}

def require(ok,message):
    if not ok:raise ValueError(message)

def load(path,expected):
    raw=path.read_bytes();require(len(raw)<=2**20 and hashlib.sha256(raw).hexdigest()==expected,'Exact small source '+str(path))
    m=ModuleType('_graph_readout_'+path.stem.replace('-','_'));m.__file__=str(path)
    exec(compile(raw,str(path),'exec'),vars(m));return m

def change(code,pairs):
    original=code;locations=[]
    for before,after in pairs:
        require(code.count(before)==1,'Unique graph readout seam: '+before[:70])
        index=code.index(before);locations.append((index,before,after));code=code[:index]+after+code[index+len(before):]
    inverse=code
    for index,before,after in reversed(locations):
        require(inverse[index:index+len(after)]==after,'Exact inverse source location')
        inverse=inverse[:index]+before+inverse[index+len(after):]
    require(inverse==original,'Whole source inverse');return code

def review_gate(reads,admitted,prep):
    for suffix in ('actor-review-v1.json','assembly-review-v1.json'):
        name=REVIEW+suffix;review=reads.read(H/name,PINS[name])
        require(review['source_review_passed'] is True and not review['blockers']
            and review['preparation']==admitted['source_preparation'],'Exact immutable graph source review')
        if suffix=='actor-review-v1.json':
            require(review['reviewed_source_sha256']==prep['source_sha256'],'Exact173 actor provider map')
        else:
            assembly=reads.pinned(review['assembly_preparation'])
            require(all(review['reviewed_source_sha256'].get(p)==sha for p,sha in assembly['source_sha256'].items())
                and all(assembly['source_sha256'].get(p)==sha for p,sha in prep['source_sha256'].items()),'Exact graph assembly and actor maps')

def release_gate(queue,label):
    require(queue['sensing_error'] is None,'Fresh queue sensing must succeed')
    # Release belongs to this completed job. Later disjoint/root-owned jobs do not
    # turn this receipt into an all-GPU-free assertion.
    for key in ('running','pending','orphaned_jobs'):
        for row in queue[key]:
            require((row if isinstance(row,str) else row.get('label'))!=label,'Completed graph job released from queue')
    return True

def graph_code(code):
    start=code.index("    for suffix in ('actor-review-v1.json', 'assembly-review-v1.json'):")
    end=code.index("    authority = reads.pinned(admitted['current_root_authority'])",start)
    pairs=[(code[start:end],'    _review_gate(reads,admitted,prep)\n'),
        ("and head['classic_runner'] is True and head['enforce_eager'] is True","and head['classic_runner'] is True and head['enforce_eager'] is False"),
        ("    require(resident['adapter_sha256'] == packet['identity']['adapter_sha256']","    _graph_head(head)\n    require(resident['adapter_sha256'] == packet['identity']['adapter_sha256']"),
        ("    require(queue['availability'] == {str(i): ['free',False] for i in range(6)} and not queue['running']\n            and not queue['pending'] and not queue['orphaned_jobs'] and queue['sensing_error'] is None, 'Fresh lease-aware release')",
         '    _release_gate(queue,LABEL)')]
    return change(code,pairs)

def close(reads,receipt,actor,admitted,head,resident,report,witness,rows,queue,mode):
    passive=load(PASSIVE,PASSIVE_SHA)
    raw=PASSIVE.read_text();node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='close')
    source=ast.get_source_segment(raw,node)
    source=change(source,(("'e2b-grpo-native-M2-passive-'+mode+'-root-resume-20261011-plan-v2.json'",'ASSEMBLY+mode+\'-root-plan-v1.json\''),))
    ns={**vars(passive),'PROVIDER_SHA':PROVIDER_SHA,'ASSEMBLY':ASSEMBLY}
    exec(compile(source,str(PASSIVE)+':exact_graph_plan_identity','exec'),ns)
    result=ns['close'](reads,receipt,actor,admitted,head,resident,report,witness,rows,queue,mode)
    provider=load(H/(GRAPH+'provider-v1.py'),PROVIDER_SHA);actual_m2=provider.graph_gate(witness)
    require(actual_m2 is (mode=='concurrent'),'Two-row cached graph replay required only for concurrent mode')
    require(admitted['execution_cohort']=='native_graph_sizes1_2_passive'
        and admitted['graph_configuration']==provider.GRAPH_CONFIG,'Exact separately admitted graph cohort')
    result.update(native_graph_replay_verified=True,actual_two_row_graph_replay=actual_m2,
        native_graph_observation=witness['native_graph_observation'],graph_configuration=admitted['graph_configuration'],
        graph_startup_capture_verified=True,graph_runtime_scope='Actual configured1/2 cached replay and returned original requests; full-cycle/general-fit unknown',
        numerical_qualified=False,graph_arithmetic_qualified=False,pilot_quality_qualified=False,
        broader_quality_qualified=False,performance_comparable=False,performance_best_qualified=False,
        complete_cycle_qualified=False,time_to_equivalent_quality_qualified=False,
        MFU=None,DRAM_bandwidth=None,PCIe_bandwidth=None,board_energy=None,
        release_scope='Exact completed graph job absent from running/pending/orphaned; other root-owned jobs may be active')
    return result

def lifecycle(mode):
    require(mode in ('serial','concurrent'),'Exact predeclared request schedules')
    passive=load(PASSIVE,PASSIVE_SHA);raw=PASSIVE.read_text()
    node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='lifecycle')
    source=ast.get_source_segment(raw,node)
    source=change(source,(("prep['source_count'] == 165","prep['source_count'] == 173"),
        ("H/(P+'plan-v2.json')","H/(P+'plan-v1.json')"),
        ("H/(Q+'preparation-v2.json')","H/(Q+'preparation-v1.json')"),
        ("H/(Q+'worker-v2.py')","H/(Q+'worker-v1.py')"),
        ("    exec(compile(code,str(OLD)+':passive_successor','exec'),ns)",
         "    code=_graph_code(code)\n    ns.update(_review_gate=review_gate,_graph_head=graph_head,_release_gate=release_gate)\n    exec(compile(code,str(OLD)+':passive_successor','exec'),ns)"),
        ("Q='e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-'","Q=GRAPH"),
        ("P='e2b-grpo-native-M2-passive-'+mode+'-root-resume-20261011-'","P=ASSEMBLY+mode+'-root-'"),
        ("LABEL='e2b_grpo_original_K6_passive_native_'+mode+'_timing_resume_20261011_gpu0_v2'", "LABEL='e2b_grpo_original_K6_native_graph2_'+mode+'_resume_20261011_gpu0_v1'")))
    worker=load(H/(GRAPH+'worker-v1.py'),PINS[GRAPH+'worker-v1.py'])
    ns={**vars(passive),'REVIEW':REVIEW,'PREP_SHA':PREP_SHA,'PROVIDER_SHA':PROVIDER_SHA,'close':close,
        'GRAPH':GRAPH,'ASSEMBLY':ASSEMBLY,'_graph_code':graph_code,'review_gate':review_gate,
        'graph_head':worker.check_head,'release_gate':release_gate}
    exec(compile(source,str(PASSIVE)+':graph_readout_identity_only','exec'),ns)
    return ns['lifecycle'](mode)

def main():
    args=os.sys.argv[1:]
    if len(args)!=2 or args[0]!='--read' or args[1] not in ('serial','concurrent'):
        print('{"default_off":true,"actual_reads":0}');return
    require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
        and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'CPU44/thread1/empty CUDA')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,)*2);start=time.monotonic();mode=args[1]
    result=lifecycle(mode)
    result.update(schema='e2b_native_graph2_original_pair_metadata_readout_v1',
        refreshed_utc=datetime.now(timezone.utc).isoformat(),observer_overhead_included=True,
        scope='Two original first ACTING calls; host API interval excludes actor startup/cleanup, remains descriptive and quality held.',
        resources=dict(CPU=44,wall_seconds=time.monotonic()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    output=H/(OUT+mode+'-report-v1.json')
    with output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    output.chmod(0o444)
    print(json.dumps({k:result[k] for k in ('passed','mode','native_graph_replay_verified','actual_two_row_graph_replay','completion_tokens','request_interval','resources')}))
if __name__=='__main__':main()
