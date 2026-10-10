"""Source-only actual helper/actor/queue predicates with explicit RAM I/O."""
import ast
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import time
import types

H = Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research')
P = 'e2b-grpo-private-expand-root-assembly-resume-20261011-'
read_bytes = 0


def read(path):
    global read_bytes
    p = Path(path); size = p.stat().st_size
    assert size <= 16*2**20 and read_bytes + size <= 32*2**20
    raw = p.read_bytes(); read_bytes += len(raw); return raw


def load_ref(item):
    raw = read(item['path'])
    assert len(raw) == item['bytes'] and hashlib.sha256(raw).hexdigest() == item['sha256']
    return json.loads(raw)


def run():
    started = time.monotonic()
    source_path = H/(P+'assemble-v1.py'); source = read(source_path)
    ns = dict(__name__='_source_only_assembly', __file__=str(source_path))
    exec(compile(source, str(source_path), 'exec'), ns)
    prep, review, identity, interpreter = [load_ref(ns[k]) for k in ('PREP','REVIEW','IDENTITY','INTERPRETER_IDENTITY')]
    original = load_ref(prep['retained_original_packet'])
    boot = identity['boot_id']; stamp = 10**15
    owner = dict(gpu=0,pid=5383,type='G',identity=dict(pid=5383,start_ticks=123,UID=1000,boot_id=boot,
        argv_sha256='b'*64,cwd='/',exe='/usr/lib/xorg/Xorg'),compute_uuids=[])
    dispatch = dict(schema='e2b_private_expand_fresh_root_dispatch_v1',root_authorized_once=True,boot_id=boot,
        observed_monotonic_ns=stamp,GPU0_UUID=ns['UUID'],identity_receipt=ns['IDENTITY'],header_authority=ns['IDENTITY'],
        model_stat=identity['model']['stat'],adapter_stat=identity['adapter']['stat'],
        queue_snapshot=dict(availability={str(i):['free',False] for i in range(6)},running=[],pending=[],orphaned_jobs=[],paused=False,sensing_error=None),
        owner_snapshot=dict(gpus=[dict(index=0,uuid=ns['UUID'],owners=[dict(pid=5383,type='G')])]),
        allowed_external_owners=[owner],process_identities={'5383':owner['identity']},compute_snapshot=dict(rows=[]),
        interpreter=dict(path=ns['INTERPRETER'],realpath=interpreter['realpath'],stat=interpreter['stat'],identity_receipt=ns['INTERPRETER_IDENTITY']),
        port=dict(host='127.0.0.1',port=18080,available=True),disk_headroom_bytes=4*2**30,no_service_started=True,
        lease_admission=dict(GPU0_UUID=ns['UUID'],queue_acquires_original_leases=True,worker_inherited_lease_FD_guard_retained=True,
            queue_provider=dict(path=str(ns['ROOT']/'benchmarks/training_perf/gpu_queue.py'),sha256=prep['source_sha256'][str(ns['ROOT']/'benchmarks/training_perf/gpu_queue.py')]),
            actor_provider=dict(path=str(H/'e2b_actor_density_v1.py'),sha256=prep['source_sha256'][str(H/'e2b_actor_density_v1.py')])))
    context = dict(boot_id=boot,monotonic_ns=stamp+1,model_stat=identity['model']['stat'],adapter_stat=identity['adapter']['stat'],
        interpreter_realpath=interpreter['realpath'],interpreter_stat=interpreter['stat'],source_sha256=prep['source_sha256'])
    refs = {k:dict(path=str(H/(P+'synthetic-'+k+'.json')),bytes=1,sha256='a'*64) for k in ('dispatch','decision','cost')}
    refs['assembly_script']=dict(path=str(source_path),bytes=len(source),sha256=hashlib.sha256(source).hexdigest())
    refs['independent_assembly_review']=dict(path=str(H/(P+'synthetic-independent.json')),bytes=1,sha256='a'*64)
    products = ns['construct'](prep,review,identity,original,dispatch,interpreter,context,refs)
    gates = ['pure construction exact retained packet identity', 'exact127 actor plan with separate manifest provenance']
    negatives = []
    mutations = [('root_once',lambda d:d.update(root_authorized_once=False)),
        ('stale',lambda d:d.update(observed_monotonic_ns=stamp-61*10**9)),
        ('boot',lambda d:d.update(boot_id='old')),
        ('UUID',lambda d:d.update(GPU0_UUID='other')),
        ('model_stat',lambda d:d['model_stat'].__setitem__(0,66308)),
        ('header',lambda d:d['header_authority'].update(sha256='c'*64)),
        ('Xorg_epoch',lambda d:d['process_identities'].update({'5383':{**d['process_identities']['5383'],'start_ticks':124}})),
        ('Xorg_compute',lambda d:d['compute_snapshot']['rows'].append(dict(uuid='other',pid=5383))),
        ('foreign_compute',lambda d:d['compute_snapshot']['rows'].append(dict(uuid=ns['UUID'],pid=99))),
        ('unlisted_owner',lambda d:d['owner_snapshot']['gpus'][0]['owners'].append(dict(pid=77,type='G'))),
        ('interpreter',lambda d:d['interpreter']['stat'].__setitem__(1,5)),
        ('port',lambda d:d['port'].update(available=False)),
        ('lease',lambda d:d['lease_admission'].update(worker_inherited_lease_FD_guard_retained=False)),
        ('disk',lambda d:d.update(disk_headroom_bytes=1)),
        ('service',lambda d:d.update(no_service_started=False))]
    for i in range(6): mutations.append(('queue_'+str(i),lambda d,i=i:d['queue_snapshot']['availability'][str(i)].__setitem__(0,'owned')))
    for name, mutation in mutations:
        changed=copy.deepcopy(dispatch); mutation(changed)
        try: ns['construct'](prep,review,identity,original,changed,interpreter,context,refs)
        except (ValueError,KeyError): negatives.append(name)
        else: raise AssertionError('Accepted '+name)
    empty=copy.deepcopy(dispatch);empty['allowed_external_owners']=[];empty['process_identities']={};empty['owner_snapshot']['gpus'][0]['owners']=[]
    ns['construct'](prep,review,identity,original,empty,interpreter,context,refs)
    gates.append('truthful Xorg and empty owner sets; fresh queue/proc/compute/lease/port/stat negatives')
    # Strict source-digest collaborator recognizes only declared RAM source tokens.
    # It does not claim to independently rehash any retained software or payload.
    tokens={('SOURCE:'+k+':'+v).encode():v for k,v in prep['source_sha256'].items()}
    class Hashes:
        @staticmethod
        def sha256(raw=b''):
            if raw in tokens:return types.SimpleNamespace(hexdigest=lambda:tokens[raw])
            return hashlib.sha256(raw)
    ram={str(source_path):source,ns['PREP']['path']:ns['encoded'](prep),ns['REVIEW']['path']:ns['encoded'](review),
        ns['IDENTITY']['path']:read(ns['IDENTITY']['path']), ns['INTERPRETER_IDENTITY']['path']:read(ns['INTERPRETER_IDENTITY']['path']),
        prep['retained_original_packet']['path']:read(prep['retained_original_packet']['path'])}
    # Preserve exact retained JSON bytes for the hard-coded SHA identities.
    ram[ns['PREP']['path']]=read(ns['PREP']['path']);ram[ns['REVIEW']['path']]=read(ns['REVIEW']['path'])
    for token,digest in tokens.items():ram[token.decode().split(':',2)[1]]=token
    # Source tokens must not replace the actual immutable metadata used for admission.
    for item in (ns['PREP'],ns['REVIEW'],ns['IDENTITY'],ns['INTERPRETER_IDENTITY'],prep['retained_original_packet']):ram[item['path']]=read(item['path'])
    cost=dict(schema='e2b_private_expand_actual_root_assembly_cost_v1',budget=ns['FUTURE_COST'])
    cost_ref=ns['ref'](str(H/(P+'synthetic-cost.json')),cost);ram[cost_ref['path']]=ns['encoded'](cost)
    dispatch_ref=ns['ref'](str(H/(P+'synthetic-dispatch.json')),dispatch);ram[dispatch_ref['path']]=ns['encoded'](dispatch)
    assembly_review=dict(source_review_passed=True,blockers=[],reviewed_source_sha256={**prep['source_sha256'],str(source_path):refs['assembly_script']['sha256']})
    assembly_review_ref=ns['ref'](str(H/(P+'synthetic-independent.json')),assembly_review);ram[assembly_review_ref['path']]=ns['encoded'](assembly_review)
    decision=dict(schema='e2b_private_expand_root_assembly_decision_v1',root_authorized_once=True,assembly_script=refs['assembly_script'],
        source_preparation=ns['PREP'],independent_actor_review=ns['REVIEW'],identity_receipt=ns['IDENTITY'],outputs=ns['OUTPUTS'],
        cost=cost_ref,fresh_dispatch=dispatch_ref,independent_assembly_review=assembly_review_ref)
    decision_ref=ns['ref'](str(H/(P+'synthetic-decision.json')),decision);ram[decision_ref['path']]=ns['encoded'](decision)
    # Hard-coded root metadata appears in the source map: SHA its exact retained bytes.
    source_digest_map=prep['source_sha256']
    for name in source_digest_map:
        if not ram[name].startswith(b'SOURCE:'):assert hashlib.sha256(ram[name]).hexdigest()==source_digest_map[name]
    writes={};modes=[]
    class Buffer(io.BytesIO):
        def __init__(self,name):super().__init__();self.name=name
        def fileno(self):return 42
        def __exit__(self,*args):writes[self.name]=self.getvalue();self.close()
    class RAMPath(str):
        def resolve(self):return self
        def is_absolute(self):return str(self).startswith('/')
        def exists(self):return str(self) in writes
        def is_symlink(self):return False
        def stat(self):return types.SimpleNamespace(st_size=len(ram[str(self)]))
        def read_text(self):assert str(self)=='/proc/sys/kernel/random/boot_id';return boot
        def open(self,mode):
            assert str(self) in ns['OUTPUTS'].values() and mode=='xb' and str(self) not in writes
            modes.append((str(self),mode));return Buffer(str(self))
        def chmod(self,mode):assert mode==0o444
    class RAMReads:
        def __init__(self):self.bytes=0
        def raw(self,name):self.bytes+=len(ram[str(name)]);return ram[str(name)]
        def metadata(self,item):
            raw=self.raw(item['path']);assert len(raw)==item['bytes'] and hashlib.sha256(raw).hexdigest()==item['sha256'];return json.loads(raw)
    os_fixture=types.SimpleNamespace(environ={'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},
        sched_getaffinity=lambda pid:{45},fsync=lambda fd:None)
    sys_fixture=types.SimpleNamespace(argv=['assembly','--assemble','--decision',decision_ref['path'],'--decision-sha',decision_ref['sha256'],
        '--cost',cost_ref['path'],'--cost-sha',cost_ref['sha256'],'--dispatch',dispatch_ref['path'],'--dispatch-sha',dispatch_ref['sha256']])
    parser_fixture=types.SimpleNamespace(ArgumentParser=lambda **kw:Parser())
    class Parser:
        def add_argument(self,*a,**kw):pass
        def parse_args(self):return types.SimpleNamespace(assemble=True,decision=decision_ref['path'],decision_sha=decision_ref['sha256'],
            cost=cost_ref['path'],cost_sha=cost_ref['sha256'],dispatch=dispatch_ref['path'],dispatch_sha=dispatch_ref['sha256'])
    main_ns={**ns,'Reads':RAMReads,'Path':RAMPath,'os':os_fixture,'argparse':parser_fixture,'hashlib':Hashes,
        'time':types.SimpleNamespace(monotonic_ns=lambda:stamp+1),'print':lambda *a,**kw:None,
        'same_stat':lambda p:context['model_stat'] if str(p)==identity['model']['path'] else context['adapter_stat'] if str(p)==identity['adapter']['path'] else context['interpreter_stat']}
    # resolve() on the interpreter is the exact separate root identity realpath.
    RAMPath.resolve=lambda self:RAMPath(interpreter['realpath']) if str(self)==ns['INTERPRETER'] else self
    types.FunctionType(ns['main'].__code__,main_ns)()
    assert len(writes)==5 and len(modes)==5
    products={k:json.loads(writes[path]) for k,path in ns['OUTPUTS'].items() if k!='result'}
    gates.append('actual helper main creates only five declared RAM outputs with xb; exact independent review and root decision')
    retained_writes=copy.deepcopy(writes)
    try:types.FunctionType(ns['main'].__code__,main_ns)()
    except ValueError:negatives.append('main_existing_output')
    else:raise AssertionError('Repeated assembly accepted')
    assert writes==retained_writes
    writes.clear();missing=copy.deepcopy(assembly_review)
    missing['reviewed_source_sha256'].pop(str(H/'e2b_actor_density_v1.py'))
    missing_ref=ns['ref'](assembly_review_ref['path'],missing)
    missing_decision={**decision,'independent_assembly_review':missing_ref}
    missing_decision_ref=ns['ref'](decision_ref['path'],missing_decision)
    ram[assembly_review_ref['path']]=ns['encoded'](missing);ram[decision_ref['path']]=ns['encoded'](missing_decision)
    original_parse=Parser.parse_args
    Parser.parse_args=lambda self:types.SimpleNamespace(assemble=True,decision=missing_decision_ref['path'],decision_sha=missing_decision_ref['sha256'],
        cost=cost_ref['path'],cost_sha=cost_ref['sha256'],dispatch=dispatch_ref['path'],dispatch_sha=dispatch_ref['sha256'])
    try:types.FunctionType(ns['main'].__code__,main_ns)()
    except ValueError:negatives.append('published_review_missing_lease_provider')
    else:raise AssertionError('Incomplete actual review artifact accepted')
    assert writes=={}
    Parser.parse_args=original_parse;ram[assembly_review_ref['path']]=ns['encoded'](assembly_review);ram[decision_ref['path']]=ns['encoded'](decision)
    writes.update(retained_writes)
    gates.append('actual main existing-output and incomplete published provider review reject before writes')
    # Run the original actor current_gate, not a resolver stub, against generated outputs.
    worker_path=H/'e2b-grpo-private-expand-actor-resume-20261011-worker-v1.py';worker_source=read(worker_path)
    tree=ast.parse(worker_source);wanted={'require','metadata','packet_rebind','external_owner_contract','current_gate'}
    body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted]
    class SourcePath(RAMPath):
        def read_bytes(self):return ram[str(self)] if str(self) not in writes else writes[str(self)]
        def stat(self):return types.SimpleNamespace(st_size=len(self.read_bytes()))
    actor_ns=dict(json=json,os=types.SimpleNamespace(environ={'CUDA_VISIBLE_DEVICES':ns['UUID']}),Path=SourcePath,hashlib=Hashes,
        UUID=ns['UUID'],PREPARATION=SourcePath(ns['PREP']['path']))
    exec(compile(ast.Module(body=body,type_ignores=[]),str(worker_path)+':actual-current-gate','exec'),actor_ns)
    assert actor_ns['current_gate'](products['plan'],prep,ns['PREP'])==boot
    gates.append('actual frozen actor current_gate accepts generated authority/packet/exact127 map')
    altered=copy.deepcopy(products['plan']);altered['source_sha256'][str(source_path)]='f'*64
    try:actor_ns['current_gate'](altered,prep,ns['PREP'])
    except ValueError:negatives.append('actor_extra_source_key')
    else:raise AssertionError('Actor extra-source gate lost')
    altered_packet=copy.deepcopy(products['packet']);altered_packet['seeds'][0]+=1
    try:actor_ns['packet_rebind'](altered_packet,original)
    except ValueError:negatives.append('objective_seed_changed')
    else:raise AssertionError('Objective packet mutation accepted')
    queue_path=ns['ROOT']/'benchmarks/training_perf/gpu_queue.py';queue_source=read(queue_path)
    node=next(n for n in ast.parse(queue_source).body if isinstance(n,ast.FunctionDef) and n.name=='validate')
    import math
    queue_ns=dict(Path=Path,sys=sys,math=math,ROOT=ns['ROOT'],SCRIPTS=ns['ROOT']/'benchmarks/training_perf',
        sha=lambda name:products['manifest']['source_sha256'][str(name)])
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(queue_path)+':actual-validate','exec'),queue_ns)
    assert queue_ns['validate'](products['manifest'])==products['manifest']
    assert products['manifest']['worker_threads']==1 and products['manifest']['frozen_actor_math_threads']==2
    gates.append('actual queue.validate predicates; three CPUs, parent math1/child math2,50GiB500sGPU0')
    # Physical default-off cannot reach Reads or any output; actual source entry order.
    off_ns={**ns,'__name__':'__main__','print':lambda *a,**kw:None}
    old_argv=sys.argv;sys.argv=['assembly']
    try:exec(compile(source,str(source_path)+':default-off','exec'),off_ns)
    finally:sys.argv=old_argv
    gates.append('physical __main__ default-off has no reads/outputs/actors')
    # All source-only real writes occur after the proof, to the single owned receipt.
    result=dict(schema='e2b_private_expand_root_assembly_source_proof_v1',source_review_passed=True,passed=True,
        gates=gates,negative_controls=negatives,blockers=[],helper_ref=refs['assembly_script'],
        reused_actor_review=ns['REVIEW'],source_preparation=ns['PREP'],current_boot_identity=ns['IDENTITY'],
        interpreter_identity=ns['INTERPRETER_IDENTITY'],source_metadata_read_bytes=read_bytes,
        wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        RAM_outputs=5,actual_admission_outputs=0,source_digest_collaborator='Exact declared source-token map; retained metadata and generated output SHA are real. No current source hashing claim.',
        actual_payload_header_DSO_archive_trace_bytes=0,GPU_calls=0,framework_imports=0,services=0,queue_actions=0,leases=0,
        runtime_earned=False,performance_qualified=False,quality_qualified=False,whole_cycle_qualified=False)
    return result


if __name__=='__main__':
    result=run();path=H/(P+'proof-v1.json')
    with path.open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(dict(passed=result['passed'],gates=len(result['gates']),negatives=len(result['negative_controls']),source_bytes=result['source_metadata_read_bytes'])))
