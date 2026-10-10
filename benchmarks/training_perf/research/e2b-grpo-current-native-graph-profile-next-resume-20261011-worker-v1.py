"""Default-off one native graph1 diagnostic; original actor gates stay mandatory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
from types import ModuleType

HERE = Path(__file__).resolve().parent
PREFIX = 'e2b-grpo-current-native-graph-profile-next-resume-20261011-'
PREPARATION = HERE / (PREFIX + 'preparation-v1.json')
ACTOR = HERE / 'e2b-grpo-private-expand-actor-resume-20261011-worker-v1.py'
ACTOR_SHA = '2625e8dba6130a15f68eaa9976a0775a9ee630b4fd8551ea45749fd4f9098214'
CONSTRUCTOR = HERE / 'e2b-grpo-private-expand-actor-readout-prep-resume-20261011-profile-source-v1.py'
CONSTRUCTOR_SHA = '408b3c9ca1ae0d69486829de7048b4f0dc497a04fab8762eec5dd2ad056b48d6'
RAW_CAP, ARTIFACT_CAP = 128 * 2**20, 256 * 2**20
COST = dict(CPU_threads=3, actor_threads=2, parent_threads=1, aggregate_RSS_GiB=50,
    GPU_added_MiB=30000, original_arm_external_seconds=240, queue_external_seconds=270,
    raw_trace_bytes=RAW_CAP, artifact_bytes=ARTIFACT_CAP,
    source_admission_read_bytes=64*2**20, metadata_read_bytes=8*2**20)
_metadata_bytes = 0

def require(ok, message):
    if not ok: raise ValueError(message)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def metadata(ref):
    global _metadata_bytes
    path = Path(ref['path'])
    require(path.is_absolute() and path.resolve() == path and not path.is_symlink()
            and path.stat().st_size == ref['bytes'] <= 2*2**20
            and _metadata_bytes + ref['bytes'] <= COST['metadata_read_bytes'], 'Canonical bounded pinned metadata before read')
    data = path.read_bytes(); _metadata_bytes += len(data)
    require(len(data) == ref['bytes'] and hashlib.sha256(data).hexdigest() == ref['sha256'], 'Metadata SHA/size')
    return json.loads(data)

def ref(path):
    path = Path(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))

def load(path, digest):
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, 'Frozen source module identity')
    module = ModuleType('_native_graph_profile_' + Path(path).stem)
    module.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), vars(module))
    return module

def profile_gate(permit, permit_ref, output):
    require(permit['schema'] == 'e2b_current_native_graph_profile_root_permit_v1'
            and permit['root_authorized_once'] is True and permit['dispatch_admitted'] is True
            and permit['default_off'] is False and permit['arm'] == 'native'
            and permit['cost_limits'] == COST, 'Explicit fresh native-only profile admission/cost')
    require(output.is_absolute() and output.resolve() == output and not output.exists()
            and str(output) == permit['output'] and permit['permit'] == permit_ref['path'], 'Fresh exact canonical output/permit')
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    require(permit['boot_id'] == boot and permit['UUID'] == 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
            and os.environ.get('CUDA_VISIBLE_DEVICES') == permit['UUID']
            and sorted(os.sched_getaffinity(0)) == permit['allocated_cores'] and len(permit['allocated_cores']) == 3,
            'Fresh current boot/exact GPU0/three leased CPUs')
    require(0 <= time.monotonic_ns() - permit['issued_monotonic_ns'] <= 60*10**9,
            'Fresh permit at physical worker entry')
    prep = metadata(permit['profile_preparation'])
    require(permit['profile_preparation']['path'] == str(PREPARATION), 'Current profile preparation')
    expected = {**prep['source_sha256'], str(PREPARATION): permit['profile_preparation']['sha256']}
    require(permit['profile_source_sha256'] == expected and expected[str(Path(__file__))] == sha(__file__),
            'Exact published profile source union/self identity')
    review = metadata(permit['independent_review']); admission = metadata(permit['root_source_admission']); cost = metadata(permit['root_cost'])
    require(review['source_review_passed'] is True and review['blockers'] == []
            and all(review['reviewed_source_sha256'].get(p) == d for p,d in prep['source_sha256'].items()),
            'Published complete independent map, not a fixture-only map')
    require(admission['passed'] is True and admission['profile_preparation'] == permit['profile_preparation']
            and admission['independent_review'] == permit['independent_review']
            and admission['profile_source_sha256'] == expected and admission['arm'] == 'native'
            and admission['framework_GPU_calls'] == 0, 'Actual external root source admission')
    require(cost['schema'] == 'e2b_current_native_graph_profile_root_cost_v1' and cost['limits'] == COST
            and cost['decision'] == 'original_native_graph_decode_diagnostic_only', 'Exact predeclared root profile cost')
    actor_plan = metadata(permit['actor_plan'])
    require(actor_plan['current_root_authority'] == permit['current_actor_authority']
            and actor_plan['source_sha256'] == prep['original_actor_source_sha256'], 'Original exact127 source/authority plan')
    authority = metadata(permit['current_actor_authority'])
    require(authority['fresh_dispatch'] == permit['fresh_dispatch'], 'Fresh actor/profile dispatch binding')
    for path,digest in prep['added_profile_source_sha256'].items():
        require(sha(path) == digest, 'Added profile source changed')
    closed = metadata(prep['closed_native_actor_readout'])
    require(closed['passed'] is True and closed['arms']['native']['graph']['actual_replays'] == 407
            and closed['queue_C0_exit_code'] == 0, 'Earned original native integration prerequisite')
    require(all(permit[k] is False for k in ('performance_qualified','quality_qualified','whole_cycle_qualified','automatic_promotion')),
            'Diagnostic qualification holds')
    return prep, actor_plan

def artifact_gate(output, final=False):
    output = Path(output); files = []
    for path in output.rglob('*'):
        require(not path.is_symlink() and path.resolve() == path, 'Canonical artifact tree; no symlink aliases')
        if path.is_file():
            stat = path.stat(); files.append((path,stat))
    require(sum(s.st_size for _,s in files) <= ARTIFACT_CAP, '256MiB sampled retained artifact limit')
    traces = [(p,s) for p,s in files if p.name.endswith('.pt.trace.json') or p.name.endswith('.pt.trace.json.tmp')]
    require(all(s.st_size <= RAW_CAP for _,s in traces), '128MiB raw/native temporary trace stat limit')
    if final:
        finalized = [(p,s) for p,s in traces if p.name.endswith('.pt.trace.json')]
        require(len(finalized) == 1 and not any(p.name.endswith('.tmp') for p,_ in traces), 'One finalized raw trace, no incomplete export')
        path,stat = finalized[0]
        require(0 < stat.st_size <= RAW_CAP, 'Nonempty finalized raw trace')
        return dict(path=str(path), bytes=stat.st_size, stat=[stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns],
                    sha256=None, metadata_stage=True, raw_trace_independent_hash=False,
                    raw_trace_validity_and_attribution='HELD for separate one-read/hash decoder',
                    total_artifact_bytes=sum(s.st_size for _,s in files), enforcement='sampled stat, native buffer overshoot/peak fit unknown')

def factory(actor, graph, plan):
    constructor = load(CONSTRUCTOR, CONSTRUCTOR_SHA)
    original, base = actor.fork_source(graph)
    code, seams = constructor.build(original)
    extra = [("def gate():\n        require(", "def gate():\n        _profile_artifact_gate(output)\n        require("),
        ("rpc('profile',[False],output/'profile-stop.json')", "rpc('profile',[False],output/'profile-stop.json')\n                record['profile_inventory']=_profile_artifact_gate(output,final=True)")]
    profiled = code
    for old,new in extra:
        require(profiled.count(old) == 1, 'Unique artifact-stat profile seam')
        profiled = profiled.replace(old,new,1)
    inverse = profiled
    for old,new in reversed(extra): inverse = inverse.replace(new,old,1)
    require(inverse == code, 'Whole artifact-stat-only inverse')
    provenance = dict(original_private_actor_source=base, profile_seams=seams, artifact_stat_seams=extra,
        actual_profile_entry=str(Path(__file__)), actual_profile_entry_sha256=sha(__file__),
        composed_profile_source_sha256=hashlib.sha256(profiled.encode()).hexdigest(),
        diagnostic_only=True, profile_configuration=constructor.PROFILE_CONFIG)
    def head(fields):
        graph.check_head(fields,'graph'); actor.check_binding(fields['private_expand_binding'],'native'); return fields
    def observation(witness, arm):
        result = graph.check_observation(witness,arm)
        actor.check_binding(witness['private_expand_binding'],'native'); return result
    def command(packet, arm, output):
        require(arm == 'graph' and plan['expand_arm'] == 'native', 'Native graph only')
        return constructor.profile_command(actor.actor_command(graph,packet),output)
    return profiled, dict(__name__='_current_native_graph_profile', __file__=str(Path(__file__)),
        _check_head=lambda fields,arm:head(fields), _check_observation=observation, _profile_actor_command=command,
        _entry_sha=lambda:sha(__file__), _source_fork=lambda:provenance,
        _current_graphics_gate=actor.current_graphics_gate, _current_external_owners=actor.current_external_owners,
        _profile_artifact_gate=artifact_gate)

def execute(code, namespace, arm_plan, path, output):
    exec(compile(code,str(Path(__file__))+':original-native-graph-profile-source', 'exec'),namespace)
    return namespace['run'](arm_plan,path,output)

def run(permit, permit_ref, output):
    prep, plan = profile_gate(permit,permit_ref,output)
    actor = load(ACTOR, ACTOR_SHA)
    actor_prep = metadata(prep['original_actor_preparation'])
    boot = actor.current_gate(plan,actor_prep,prep['original_actor_preparation'])
    graph = actor.graph_provider()
    require(plan['budget'] == graph.BUDGET and plan['graph_configuration'] == graph.GRAPH_CONFIG, 'Original arm resource/math/graph limits')
    allocation = sorted(os.sched_getaffinity(0)); started = time.monotonic()
    arm_plan = dict(plan,schema='e2b_decode_graph_actor_plan_v1',private_expand_schema='e2b_private_registered_expand_arm_v1',
                    graph_arm='graph',expand_arm='native',arms=['original'],current_root_boot_id=boot)
    code,namespace = factory(actor,graph,arm_plan)
    output.mkdir(); path = output/'native.plan.json'; graph.write(path,arm_plan)
    report = dict(schema='e2b_current_native_graph_profile_runtime_v1',status='STARTING',permit=permit_ref,
        actor_plan=permit['actor_plan'],native_arm_plan=ref(path),profile_entry=ref(__file__),profiled_diagnostic=True,
        performance_qualified=False,quality_qualified=False,whole_cycle_qualified=False,automatic_promotion=False,
        metadata_stage=True,raw_trace_independent_hash=False,profiled_attribution_qualified=False)
    old_alarm = signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(RuntimeError('Original240s arm deadline')))
    signal.alarm(240)
    try:
        code = execute(code,namespace,arm_plan,path,output/'native')
        result = graph.read(output/'native/decode-graph-actor.json')
        require(code == 0 and result['status'] == 'SINGLE_ARM_DECODE_GRAPH_PROBE_RETAINED', 'Original native request/graph/sampler/cleanup closure')
        report.update(status='NATIVE_GRAPH_PROFILE_METADATA_RETAINED_RAW_ATTRIBUTION_HELD',native_result=ref(output/'native/decode-graph-actor.json'),
                      trace_inventory=artifact_gate(output,final=True))
    except BaseException as error:
        report.update(status='FAILURE_RETAINED',error=repr(error))
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM,old_alarm); os.sched_setaffinity(0,allocation)
        report['wall_seconds'] = time.monotonic()-started
        graph.write(output/'profile-runtime.json',report)
    artifact_gate(output)
    require(not any(m in sys.modules for m in ('torch','vllm','triton')), 'Parent remains framework-free')
    return 0 if report['status']=='NATIVE_GRAPH_PROFILE_METADATA_RETAINED_RAW_ATTRIBUTION_HELD' else 1

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--permit');parser.add_argument('--permit-sha');parser.add_argument('--output')
    args = parser.parse_args()
    if not args.run:
        require(not args.permit and not args.permit_sha and not args.output, 'Default-off has no actor inputs')
        print(json.dumps(dict(status='DEFAULT_OFF',GPU_calls=0,services_started=0,framework_imports=0)));return
    require(args.permit and args.permit_sha and args.output, 'Exact root permit/output required')
    path = Path(args.permit)
    require(path.is_absolute() and path.stat().st_size <= 2*2**20, 'Bound permit before read')
    permit_ref = dict(path=str(path),bytes=path.stat().st_size,sha256=args.permit_sha)
    permit = metadata(permit_ref)
    raise SystemExit(run(permit,permit_ref,Path(args.output)))

if __name__ == '__main__':
    sys.path.insert(0,str(HERE));sys.dont_write_bytecode=True
    main()
