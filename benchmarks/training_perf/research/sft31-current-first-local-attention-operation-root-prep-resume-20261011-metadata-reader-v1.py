"""Default-off, metadata-only recovery of one exact failed attention postcheck."""
import argparse, ast, hashlib, json, math, os, re, sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-first-local-attention-operation-root-prep-resume-20261011-'
CAPTURE = 'sft31-current-first-local-attention-reference-resume-20261011-'
LABEL = 'sft31_current_first_local_attention_capture_candidate_resume_20261011_v1'
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
ACTIVE = JOB/'worker/candidate'
PREP = HERE/(CAPTURE+'preparation-v1.json')
PREP_SHA = 'db8747ba3d155684c65cac203f2d6c76e68c81d1a8c3f401dde4fe7b1861589c'
AP = HERE/(CAPTURE+'admitted-candidate-v1.json')
RECEIPT_SHA = '3b18fe48c5c5e9bc19b85dbc011d3d74144151f50bc93222bab7d1e79c820b45'
OLD_ENDPOINT = "plan['numerical_capture']['contract']['productive_updates']==1"
NEW_ENDPOINT = "plan['numerical_capture']['contract']==attention_contract"

def require(ok, message):
    if not ok: raise ValueError(message)

def ref(path, data):
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

class Metadata:
    def __init__(self): self.bytes=0; self.records={}; self.raw={}
    def bytes_read(self, path):
        p=Path(path)
        require(p.is_absolute() and p.resolve()==p and not p.is_symlink() and p.is_file(), 'Canonical metadata')
        require(p.suffix=='.json' or p in (JOB/'log.txt', ACTIVE/'launcher.log'), 'Metadata only; payload denied')
        require(p.is_relative_to(HERE) or p.is_relative_to(JOB), 'Exact source metadata/job namespace')
        if str(p) in self.raw: return self.raw[str(p)]
        before=p.stat(); require(before.st_size<=2*2**20 and self.bytes+before.st_size<=16*2**20, 'Metadata pre-read bounds')
        with p.open('rb') as f:
            fd_before=os.fstat(f.fileno())
            data=f.read(before.st_size+1)
            fd_after=os.fstat(f.fileno())
            identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
            require(identity(before)==identity(fd_before)==identity(fd_after) and len(data)==before.st_size,
                    'Bounded physical metadata read and matching descriptor')
        after=p.stat()
        require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==
                (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns), 'Stable metadata identity')
        self.bytes+=len(data); self.raw[str(p)]=data; self.records[str(p)]=ref(p,data)
        return data
    def read(self,path): return json.loads(self.bytes_read(path))

def load(path,name):
    # Frozen predecessor loaders are stdlib-only and remain byte-for-byte intact.
    scope={'__name__':name,'__file__':str(path)}
    exec(compile(Path(path).read_bytes(),str(path),'exec'),scope)
    return SimpleNamespace(**scope)

def definition(source,name):
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.get_source_segment(source,node)

def validators(prep):
    base=load(Path(prep['arms']['candidate']['controller']['path']),'offline_frozen_combined_controller')
    source=definition(base._source,'verify_combined')
    old="n == 6 if plan['sustained_runtime']['mode'] == 'integration'"
    require(source.count(old)==1, 'Existing one-Adam endpoint seam')
    source=source.replace(old,old.replace('6','1'),1)
    selected=definition(base.accounting_source,'selected_lengths')
    require(selected.count("len(report['rows'])==7")==1, 'Existing two-row selected-policy seam')
    selected=selected.replace("len(report['rows'])==7","len(report['rows'])==2",1)
    original=definition(base._cache._v3_source,'verify_cache')
    old="n==6 and plan['expected_cache_counts']==worker.cache_counts(n)"
    require(original.count(old)==1, 'Existing cache endpoint source')
    failed=original.replace(old,"n==1 and plan['expected_cache_counts']==worker.cache_counts(6) and "+OLD_ENDPOINT,1)
    repaired=failed.replace(OLD_ENDPOINT,NEW_ENDPOINT,1)
    require(repaired.replace(NEW_ENDPOINT,OLD_ENDPOINT,1)==failed, 'Single obsolete contract-key inverse')
    namespace={**vars(base),'worker':base.worker,'attention_contract':prep['capture_contract']}
    exec(compile(selected+'\n'+repaired+'\n'+source,__file__+':offline_one_predicate_recovery','exec'),namespace)
    prior={**namespace};exec(compile(failed,__file__+':retained_failed_predicate','exec'),prior)
    observer=load(HERE/(CAPTURE+'observer-v1.py'),'offline_unchanged_attention_observer')
    return base,namespace['verify_combined'],prior['verify_cache'],observer,dict(
        repaired_cache_sha256=hashlib.sha256(repaired.encode()).hexdigest(),
        failed_cache_sha256=hashlib.sha256(failed.encode()).hexdigest(),
        only_new_recovery_seam=dict(before=OLD_ENDPOINT,after=NEW_ENDPOINT))

def close(meta):
    prep=meta.read(PREP); require(meta.records[str(PREP)]['sha256']==PREP_SHA, 'Frozen attention preparation')
    plan=meta.read(AP); parent=meta.read(JOB/'receipt.json'); child=meta.read(ACTIVE/'receipt.json')
    job=meta.read(JOB/'job.json'); launch=meta.read(JOB/'launch.json'); child_launch=meta.read(ACTIVE/'launch.json')
    log=meta.bytes_read(JOB/'log.txt').decode(); child_log=meta.bytes_read(ACTIVE/'launcher.log').decode()
    require(meta.records[str(JOB/'receipt.json')]['sha256']==RECEIPT_SHA and parent['exit_code']==1
        and parent['label']==LABEL and not parent['timed_out'] and parent['reason']=='completed'
        and log.rstrip().endswith("KeyError: 'productive_updates'")
        and 'in verify_cache' in log and 'in verify_combined' in log,
        'Only this exact retained parent postcheck failure is eligible')
    require(child['exit_code']==0 and child['mode']=='candidate'
        and child['plan_SHA256']==meta.records[str(AP)]['sha256']
        and child['command']==child_launch['command'] and child_launch['outer_plan_sha256']==child['plan_SHA256']
        and job['label']==launch.get('label',job['label'])==LABEL and job['gpus']==list(range(6))
        and launch['job_sha256']==meta.records[str(JOB/'job.json')]['sha256']
        and parent['command']==launch['command']
        and all(job['source_sha256'].get(p)==sha for p,sha in plan['source_sha256'].items())
        and launch['source_sha256']==job['source_sha256'], 'Actual queue/AP/source/child command joins')
    for rank in range(6):
        require(re.search(r'\['+str(rank)+r'\] NCCL INFO .*rank '+str(rank)+r' nranks 6 .* - Destroy COMPLETE',child_log),
                'All-six successful native communicator destruction')
    base,verify,failed_cache,observer,seam=validators(prep)
    worker=base.worker; prior_read,prior_write=worker.read,worker.write; writes={}
    try:
        worker.read=meta.read
        worker.write=lambda path,value:writes.__setitem__(str(path),value)
        result=meta.read(ACTIVE/'result.json')
        require(result['measured_loop']['updates']==1 and result['numerical_capture_only'] is True
            and result['capture_timing_excluded_from_performance'] is True
            and result['measured_loop']['profiling_diagnostic'] is True
            and result['measured_loop']['throughput_comparable'] is False
            and result['world_size']==6 and result['uuids']==plan['GPU_UUIDs']
            and result['inputs_sha256']==plan['original_corpus']['sha256'], 'Native updates semantics and diagnostic scope')
        for rank,report in enumerate(result['per_rank']):
            original=meta.read(ACTIVE/f'rank{rank}.json')
            require(original['rank']==report['rank']==rank and len(report['rows'])==len(original['rows'])==2
                and all(all(row.get(key)==value for key,value in raw.items())
                    and set(row)-set(raw)==(set() if index==0 else {'root_complete_seconds','root_complete_nanoseconds'})
                    for index,(raw,row) in enumerate(zip(original['rows'],report['rows'])))
                and len(report['parameter_names'])==len(set(report['parameter_names']))==220
                and report['rows'][0]['repetition']==0 and report['rows'][0]['warmup'] is True
                and report['rows'][1]['repetition']==1 and report['rows'][1]['warmup'] is False
                and all(row['optimizer_step']==1 and row['global_target_tokens']==417 for row in report['rows']),
                'All-rank warm Adam1/reset/productive Adam1 rows')
        # The old guard must reproduce the actual missing-key failure, without alias injection.
        try: failed_cache(ACTIVE,plan,[],1)
        except KeyError as error: require(error.args==('productive_updates',),'Exact retained key failure')
        else: raise ValueError('Failed control unexpectedly accepted')
        verify(ACTIVE,plan)                  # Entire real inherited combined validator.
        observer.verify(ACTIVE,plan,'candidate',worker)  # Entire unchanged metadata/stat verifier.
    finally: worker.read,worker.write=prior_read,prior_write
    record=writes[str(ACTIVE/'all-rank-attention-capture-closure.json')]
    record.update(parent_C0_exit_code=1,child_exit_code=0,parent_job_success=False,
        metadata_postcheck_recovery=True,raw_records_modified=False,actual_job_label=LABEL,
        recovery_predicate=seam,verified_combined_closure=writes[str(ACTIVE/'all-rank-combined-closure.json')],
        all_six_native_communicators_destroyed=True,metadata_only=True,payload_bytes_read=0,
        payload=meta.read(ACTIVE/'rank5.attention.json')['payload'],
        capture_metadata=meta.records[str(ACTIVE/'rank5.attention.json')],
        source_preparation=meta.records[str(PREP)],admitted_capture_plan=meta.records[str(AP)],
        evidence=list(meta.records.values()),metadata_bytes_read=meta.bytes,
        finite_qualified=False,training_quality_qualified=False,fit_qualified=False,gain_qualified=False)
    return record

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--read',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.read: print('{"default_off":true,"payload_bytes_read":0}');return
    require(args.output==HERE/(PREFIX+'metadata-closure-v1.json') and not args.output.exists(), 'Owned create-only metadata output')
    value=close(Metadata()); data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
    require(len(data)<=2**20,'1MiB closure cap')
    with args.output.open('xb') as handle:handle.write(data)
    print(json.dumps(dict(passed=True,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),payload_bytes_read=0)))

if __name__=='__main__':main()
