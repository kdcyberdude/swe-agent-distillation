"""Compact-source preparation; archive, optimizer payload and final readout held."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import sft31_row_only_cached6_isolated_perf_readout_resume_20261009_v3 as r


def main():
    began=time.monotonic()
    r.require(sorted(os.sched_getaffinity(0))==[44] and not os.environ.get('CUDA_VISIBLE_DEVICES')
        and all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')), 'Owned CPU44/math1 preparation')
    gpu_prep,plan=r.read(r.gpu.PREP),r.read(r.gpu.AP)
    mf=r.HERE/'sft31-row-only-cached6-isolated-perf-resume-20261009-manifest-admitted-v1.json'
    metadata=[r.PAIR/name for name in ('job.json','launch.json','receipt.json','worker/result.json')]
    job,launch,receipt,summary=[r.read(path) for path in metadata]
    r.old.closed(receipt,label=plan['job_label'])
    r.require(job==r.read(mf) and job['source_sha256']==launch['source_sha256']=={**plan['source_sha256'],str(r.gpu.AP):r.sha(r.gpu.AP)}
        and summary['order']==list(r.ARMS) and all(value['exit_code']==0 for value in summary['arm_receipts']), 'Actual closed new pair/AP/MF metadata')
    heldout_path,heldout_sha=r.quality_reference(plan)
    joined=r.HERE/(r.STEM+'root-isolation-schema-join-'+r.VERSION+'.json')
    operation=dict(job=str(r.PAIR),admitted_plan=str(r.gpu.AP),manifest=str(mf))
    observed_items={arm:dict(receipt=r.read(r.PAIR/'worker'/arm/'receipt.json')) for arm in r.ARMS}
    r.require('started_utc' not in receipt and launch['started_utc'], 'Real outer clock provenance regression')
    r.isolation(dict(path=str(joined),sha256=r.sha(joined)),operation,plan,receipt,observed_items)
    audit_path=r.HERE/(r.STEM+'metadata-guard-audit-v3-r2.json');audit=r.read(audit_path)
    r.require(audit['status']=='PASS_METADATA_GUARDS_ONLY' and audit['metadata_predicates']==651
        and audit['failures']==[], 'Complete actual metadata predicate audit before another archive pass')
    rejected=[]
    def reject(name,call):
        try:call()
        except (ValueError,KeyError,FileNotFoundError):rejected.append(name)
        else:raise ValueError('Missing rejection: '+name)
    reject('failed_actual_receipt',lambda:r.old.closed({**receipt,'exit_code':1}))
    reject('wrong_actual_job',lambda:r.outer(dict(job='wrong',admitted_plan=str(r.gpu.AP),manifest=str(mf))))
    reject('undeclared_arm',lambda:r.child('other',{}, {}, {}))
    reject('ambiguous_helper_source_seam',lambda:r.lift(r.old.child,(('require','altered'),)))
    reject('absent_helper_source_seam',lambda:r.lift(r.old.outer,(('not_a_represented_source_seam','altered'),)))
    reject('arbitrary_hold_reason',lambda:r.held_reason_provenance({**job,'hold_reason':'another reason'},plan))
    reject('held_manifest_not_admitted',lambda:r.held_reason_provenance({**job,'dispatch_allowed':False},plan))
    binder=r.HERE/'sft31_row_only_cached6_isolated_perf_readout_bind_resume_20261009_v3.py'
    cli={}
    for source in (Path(r.__file__),binder):
        call=subprocess.run([sys.executable,str(source)],capture_output=True,text=True,check=True,timeout=10)
        cli[source.name]=json.loads(call.stdout)
        r.require(cli[source.name]==dict(default_off=True,framework_imports=0,GPU_calls=0), 'Actual default-off command')
    local=[Path(__file__).resolve(),Path(r.__file__),binder,Path(r.old.__file__),Path(r.stats.__file__),Path(r.stats.v1.__file__),
        Path(r.old.gpu.__file__),Path(r.gpu.__file__),r.gpu.PREP,r.gpu.AP,mf,*metadata,
        Path(plan['pilot_quality_reuse']['evidence']['path']),
        r.HERE/'sft31_row_only_cached6_isolated_perf_readout_resume_20261009_v1.py',
        r.HERE/'sft31_row_only_cached6_isolated_perf_readout_isolation_resume_20261009_v1.py',joined,
        r.HERE/'sft31-row-only-cached6-isolated-perf-resume-20261009-root-isolation-assessment-v1.json',
        r.HERE/'sft31_row_only_cached6_isolated_perf_readout_resume_20261009_v2.py',
        r.HERE/'sft31_row_only_cached6_isolated_perf_readout_isolation_resume_20261009_v2.py',r.HELD_MANIFEST,
        r.HERE/'sft31_row_only_cached6_isolated_perf_readout_metadata_resume_20261009_v3.py',audit_path,
        r.HERE/(r.STEM+'metadata-guard-audit-v3.json'),
        r.HERE/(r.STEM+'root-bind-failure-v2.json')]
    r.require(all(path.stat().st_size<=2*2**20 for path in local), 'Only compact source/metadata preparation')
    sources={**plan['source_sha256'],**{str(path):r.sha(path) for path in local}}
    proof=dict(schema='isolated_cached6_CPU_reader_source_metadata_proof_v1',status='PASS_HELD_READER_SOURCE_AND_REAL_CLOSED_METADATA',
        created_utc=datetime.now(timezone.utc).isoformat(),source_adapters=r.ADAPTER_PROOFS,negative_rejections=rejected,
        actual_outer_clock_regression='PASS: receipt has finish only; pinned launch supplies actual start. Root quiet interval covers both and every child. Source/lease/export/quality joins remain deferred.',
        actual_metadata_predicate_audit=dict(path=str(audit_path),sha256=r.sha(audit_path),predicates=651,failures=[]),
        manifest_carryover='Exact immutable held MF SHA/full-object join permits only signed root admission flags and source closure to differ. Original hold prose is retained metadata, not an active veto after actual source/resource/queue admission. Arbitrary hold reasons and held flags remain rejected.',
        no_quality_result_ABI='Actual existing optional CLI omits heldout_quality entirely; v3 requires absent key, absent quality.json and all-rank fresh_NLL=false. No scores invented.',
        default_off_actual_CLI=cli,actual_operation=dict(job=str(r.PAIR),admitted_plan=str(r.gpu.AP),manifest=str(mf)),
        actual_terminal=dict(receipt_path=str(r.PAIR/'receipt.json'),receipt_sha256=r.sha(r.PAIR/'receipt.json'),exit_code=0,
            finished_utc=receipt['finished_utc'],both_child_exit_codes=[value['exit_code'] for value in summary['arm_receipts']]),
        reused_quality_fixture=dict(path=heldout_path,sha256=heldout_sha,fresh_evaluation=False),
        source_contract='Inherited source bodies invert completely. Only storage paths, actual new operation bindings, omitted fresh-quality validation and honest NLL freshness metadata differ. Original lease/UUID/allocator/gradient/six-update/Adam/export gates retained.',
        qualification=dict(performance=False,pilot_reuse=False,numerical=False,broader_quality=False),
        deferred=['actual current/archive source sweep','actual six-rank child/runtime/lease checks','adapter/Adam/gradient payload/header checks','old source/export/pilot joins','actual root isolation assessment','root CPU admission and terminal readout'],
        resources=dict(CPU_affinity=sorted(os.sched_getaffinity(0)),math_threads=1,seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,AS_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
            compact_source_and_metadata_bytes=sum(path.stat().st_size for path in local),framework_imports=0,GPU_calls=0,
            tensor_or_checkpoint_reads=0,source_archive_reads=0,queue_or_service_mutations=0))
    r.require(proof['resources']['seconds']<120 and proof['resources']['peak_RSS_bytes']<=2**30
        and not any(x in sys.modules for x in ('torch','transformers','vllm')), 'Bounded metadata-only preparation')
    proof_path=r.HERE/(r.STEM+'source-proof-'+r.VERSION+'.json');r.write(proof_path,proof);sources[str(proof_path)]=r.sha(proof_path)
    prep=dict(schema='held_isolated_cached6_actual_pair_CPU_readout_preparation_v1',prepared_utc=datetime.now(timezone.utc).isoformat(),
        default_off=True,dispatch_allowed=False,source_sha256=sources,expected_GPU_job=str(r.PAIR),expected_GPU_AP=str(r.gpu.AP),
        operation=None,actual_outputs=None,concurrent_host_work=None,expected_result=str(r.RESULT),
        CPU_budget=dict(cpu_threads=1,worker_threads=1,max_ram_gib=1,reader_seconds=180,queue_seconds=220),
        pilot_reuse='Only the earned original44-task23repo95%/.01 pilot for unchanged executed per-arm source, represented checkpoint/input/seed/objective/optimizer and six-update/export contract. Fresh quality false; floating hashes diagnostic; numerical/broader quality unknown.',
        performance='Only actual fresh matched performance-only arms under root-observed host/GPU isolation. Keep loop, wholechild, conditioning, outerpair and selected-board energy separate. Never compare old NLL-inclusive wholechildren or historical838s; no quality-crossing or physics claim.',
        binding='After root grants output/archive CPU read budget, default-off binder SHA-binds actual closed outputs and root host-isolation assessment. Root admits immutable bound plan before reader execution.')
    r.write(r.PREP,prep)
    manifest=dict(label='sft31_row_only_cached6_isolated_perf_pair_CPU_readout_resume_20261009_v1',kind='cpu',gpus=[],
        command=[str(r.ROOT/'benchmarks/.venv/bin/python'),str(Path(r.__file__)),'--run','--plan',str(r.AP),'--output',str(r.RESULT)],
        cpu_threads=1,worker_threads=1,max_ram_gib=1,timeout_seconds=220,default_off=True,dispatch_allowed=False,
        diagnostic_timing=True,environment={},decision='Qualify fresh isolated cached6 loop/whole-child measurements and scoped earned implementation-pilot reuse; no new training or quality evaluation.',
        hold_reason='Actual output binding plus root CPU source/resource/host-isolation admission required.',source_sha256={**sources,str(r.PREP):r.sha(r.PREP)})
    target=r.HERE/(r.STEM+'manifest-preparation-'+r.VERSION+'.json');r.write(target,manifest)
    guide=dict(preparation=dict(path=str(r.PREP),sha256=r.sha(r.PREP)),source_proof=dict(path=str(proof_path),sha256=r.sha(proof_path)),
        manifest=dict(path=str(target),sha256=r.sha(target)),actual_GPU_job=str(r.PAIR),
        bind_after_root_archive_output_budget=[str(r.ROOT/'benchmarks/.venv/bin/python'),str(binder),'--bind','--job',str(r.PAIR),
            '--admitted-plan',str(r.gpu.AP),'--manifest',str(mf),'--host-work','ROOT_FROZEN_ISOLATION_ASSESSMENT_PATH'],
        CPU_AP=str(r.AP),expected_result=str(r.RESULT),
        root_admission='Flip only default_off/dispatch_allowed; add root_source_admission={path,sha256}. AP source closure=BOUNDsources+BOUNDpin+CPUrootreviewpin. Actual MF source closure=APsources+APpin; hold_reason=null. Run admission(AP)/queue validation before CPU-only dispatch.',
        isolation_schema='sft31_isolated_cached6_host_isolation_assessment_v1: actual operation, outer_receipt pin, GPU_UUIDs, quiet_window start/end covering outerreceipt, exact child_intervals, no_competing_GPU_jobs/no_competing_heavy_host_work/watcher_refresh_deferred/no_duration_subtraction true, violations [], evidence path/SHA pins. Compact disclosed root maintenance is permitted.',
        validation_limit='Source inverses/default-off/negative guards and actual terminal metadata verified. No archive/export/quality-reuse/isolation qualification earned by this preparation; actual readout remains held.')
    r.write(r.HERE/(r.STEM+'root-admission-guide-'+r.VERSION+'.json'),guide)
    print(json.dumps(dict(status=proof['status'],preparation=str(r.PREP),manifest=str(target),source_proof=str(proof_path),resources=proof['resources'])))


if __name__=='__main__':main()
