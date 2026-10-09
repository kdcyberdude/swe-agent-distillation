"""CPU-only eight bound record_param_comms argument records; no causal recheck."""
import argparse
import ast
import codecs
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
import time


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def identity(event):
    args = event.get('args', {})
    return (event.get('name'), event.get('cat'), event.get('ph'), event.get('pid'), event.get('tid'),
            event.get('ts'), event.get('dur'), args.get('External id'))


def expected_identity(host):
    return (host['name'], host['category'], 'X', host['pid'], host['thread'],
            host['start'], host['duration'], host['external'])


def extract_args(events, bindings):
    targets = {expected_identity(item['host']): item for item in bindings}
    require(len(targets) == len(bindings) == 4, 'Four distinct actual bound host records per rank')
    found = {}
    for event in events:
        if event.get('name') != 'record_param_comms': continue
        key = identity(event)
        if key not in targets: continue
        require(key not in found, 'Duplicate exact raw host argument witness')
        args = event.get('args', {})
        require(isinstance(args, dict) and len(json.dumps(args, allow_nan=False).encode()) <= 64*2**10,
            'Only bounded host metadata arguments may be retained')
        item = targets[key]
        require(event['ts'] + event['dur'] == item['host']['end'], 'Exact earned host endpoint changed')
        name = args.get('Collective name')
        known = isinstance(name, str) and bool(name.strip())
        fields = {label: args[label] for label in ('Collective name', 'In msg nelems', 'Out msg nelems', 'dtype',
            'Process Group Name', 'Process Group Description', 'Group size', 'Group ranks', 'Rank',
            'Global rank start', 'Global rank stride', 'Sequence number', 'Collective sequence number', 'SeqNum') if label in args}
        found[key] = {'earned_host': item['host'], 'earned_runtime': item['runtime'], 'earned_kernel': item['kernel'],
            'raw_host_identity_exact': True, 'raw_args': args, 'observed_labeled_metadata': fields,
            'declared_collective_name': name if known else None,
            'collective_type_status': 'EXPLICIT_RAW_COLLECTIVE_NAME' if known else 'UNKNOWN_RAW_COLLECTIVE_NAME_ABSENT',
            'kernel_name_used_to_infer_collective': False}
    require(len(found) == len(targets), 'An earned raw host argument record is missing or changed')
    return [found[expected_identity(item['host'])] for item in bindings]


def parser_source(path):
    source = Path(path).read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'trace_events')
    before = ast.get_source_segment(source, node)
    old, new = 'with Path(path).open() as stream:', 'with _hashed_stream(path) as stream:'
    require(before.count(old) == 1, 'Unique original bounded stream source seam')
    after = before.replace(old, new)
    require(after.replace(new, old) == before, 'Original bounded parser inverse differs')
    return before, after


def stream_parser(plan, trace):
    before_stat = list((trace.stat().st_dev, trace.stat().st_ino, trace.stat().st_size, trace.stat().st_mtime_ns))
    digest = hashlib.sha256()
    @contextmanager
    def hashed_stream(path):
        with Path(path).open('rb') as raw:
            decoder = codecs.getincrementaldecoder('utf-8')()
            class Stream:
                def read(self, size):
                    block = raw.read(size); digest.update(block)
                    return decoder.decode(block, final=not block)
            try: yield Stream()
            finally:
                for block in iter(lambda: raw.read(1 << 20), b''): digest.update(block)
    namespace = {**globals(), '_hashed_stream': hashed_stream}
    exec(compile(parser_source(plan['parser']['path'])[1], plan['parser']['path']+':same-parser-hashed-stream', 'exec'), namespace)
    return namespace['trace_events'](trace), digest, before_stat


def selfcheck():
    host = {'name':'record_param_comms','category':'cpu_op','pid':7,'thread':8,'start':10.,'duration':2.,'end':12.,'external':1}
    bindings = [{'host':{**host,'external':i},'runtime':{},'kernel':{}} for i in range(4)]
    events = [{'name':'record_param_comms','cat':'cpu_op','ph':'X','pid':7,'tid':8,'ts':10.,'dur':2.,
        'args':{'External id':i, 'Collective name':'allreduce','In msg nelems':1,'dtype':'BFloat16'}} for i in range(4)]
    require(all(r['declared_collective_name']=='allreduce' for r in extract_args(iter(events),bindings)), 'Positive explicit raw metadata fixture')
    missing = [{**r,'args':{'External id':i}} for i,r in enumerate(events)]
    require(all(r['declared_collective_name'] is None for r in extract_args(iter(missing),bindings)), 'Missing label must remain unknown')
    for changed in (events+events[:1], events[1:], [{**events[0],'tid':9}]+events[1:]):
        try: extract_args(iter(changed),bindings)
        except ValueError: pass
        else: raise ValueError('Duplicate/missing/mismatched host must fail')
    return 5


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_framework_calls":0}');return
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Metadata CPU110s')));signal.alarm(110)
    plan=read(args.plan)
    require(plan['dispatch_admitted'] is True and plan['default_off'] is False and plan['worker_sha256']==sha(__file__)
        and len(os.sched_getaffinity(0))==1 and os.environ.get('CUDA_VISIBLE_DEVICES')==''
        and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
        and args.output==Path(plan['output']) and args.output.parent.is_dir() and not args.output.exists(), 'Exact fresh CPU1/math1/emptyCUDA metadata admission')
    for path,digest in plan['source_sha256'].items(): require(sha(path)==digest,'Pinned metadata/source changed:'+path)
    authority=read(plan['earned_interval_result']['path']);receipt=read(plan['earned_CPU_receipt']['path'])
    require(authority['status']=='RETAINED_TRACE_IDENTITIES_AND_ORIGINAL_ATTRIBUTION_REPRODUCED'
        and receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
        and receipt['command'][-1]==plan['earned_interval_result']['path'], 'Reuse only actual C0 interval authority')
    ranks=[]
    for item,earned in zip(plan['ranks'],authority['ranks']):
        require(item['rank']==earned['rank'] and item['bindings']==earned['NCCL_bindings']
            and item['trace_sha256']==earned['trace_sha256'] and all(b['unique_host_runtime_binding'] is True for b in item['bindings']),
            'Exact eight previously earned host/runtime/kernel bindings required')
        trace=Path(item['trace']);events,digest,stat=stream_parser(plan,trace)
        records=extract_args(events,item['bindings'])
        require(digest.hexdigest()==item['trace_sha256'] and stat==item['trace_stat']
            ==list((trace.stat().st_dev,trace.stat().st_ino,trace.stat().st_size,trace.stat().st_mtime_ns)), 'Same complete immutable represented trace bytes')
        ranks.append({'rank':item['rank'],'trace_sha256':digest.hexdigest(),'records':records,
            'earned_NCCL_interval_union_us':earned['NCCL_interval_union_us'],'earned_NCCL_only_interval_us':earned['NCCL_only_interval_us'],
            'original_attribution_gates_unchanged':earned['original_attribution_gates_unchanged']})
    require([r['rank'] for r in ranks]==[1,4] and sum(len(r['records']) for r in ranks)==8, 'Only actual rank1/4 eight raw host witnesses')
    value={'schema':'selected_AV_eight_param_comms_argument_augmentation_v1','status':'EIGHT_EXACT_RAW_HOST_METADATA_WITNESSES_BOUND',
        'earned_interval_result':plan['earned_interval_result'],'header_semantics':plan['header_semantics'],'ranks':ranks,
        'causal_validation_repeated':False,'NCCL_wire_BW_peer_wait_physics_or_quality_claim':False,
        'scope':'Raw host arguments classify bound kernels only when explicit Collective name exists. Installed header describes instrumentation fields; it does not prove serialized label spelling or wire bytes. Rank exposed totals are reused context; args-only augmentation does not split exposed time by collective or establish a mechanism.',
        'CPU':{'affinity':sorted(os.sched_getaffinity(0)),'math_threads':1,'seconds':time.monotonic()-began,
            'actual_VmHWM_bytes':int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmHWM:')))*1024}}
    require(value['CPU']['seconds']<=110 and value['CPU']['actual_VmHWM_bytes']<=2**30,'Original CPU1GiB/110s bounds')
    with args.output.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    require(args.output.stat().st_size<=2**20,'Metadata output1MiB cap');signal.alarm(0)


if __name__=='__main__': main()
