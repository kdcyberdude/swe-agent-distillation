"""Small source/metadata fixtures only; no GPU, tensor or archive sweep."""
import copy
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import sft31_row_only_cached6_pair_readout_resume_20261009_v1 as r


def main():
    began=time.monotonic();started=datetime.now(timezone.utc).isoformat()
    r.require(sorted(os.sched_getaffinity(0))==[44] and not os.environ.get('CUDA_VISIBLE_DEVICES'), 'Owned source preparationCPU44')
    old=r.read(r.gpu.PREP);actual=r.read(r.gpu.AP)
    fixture=r.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_six_varying_quality_cached_v1_r6'
    mf,launch,receipt,result,quality=[r.read(fixture/n) for n in ('job.json','launch.json','receipt.json','worker/result.json','worker/quality.json')]
    item=dict(path=fixture,archive_root=fixture,worker_path=fixture/'worker',job=mf,result=result,quality=quality)
    verified=r.protocol(item);r.stats.verify_quality(quality);r.closed(receipt)
    rejected=[]
    def reject(name,call):
        try:call()
        except (ValueError,KeyError,FileNotFoundError):rejected.append(name)
        else:raise ValueError('Missing declared negative rejection: '+name)
    bad=copy.deepcopy(item);bad['job']['command'][bad['job']['command'].index('--repeats')+1]='8'
    reject('schedule_eight_updates',lambda:r.protocol(bad))
    bad2=copy.deepcopy(item);bad2['job']['source_sha256'][r.stats.argument(bad2['job']['command'],'inputs')]='f'*64
    reject('source_fixture_mismatch',lambda:r.protocol(bad2))
    bad3=copy.deepcopy(quality);bad3['update6']['score']['target_tokens']=2851
    reject('quality_denominator_changed',lambda:r.stats.verify_quality(bad3))
    bad4={**receipt,'exit_code':1};reject('failed_receipt',lambda:r.closed(bad4))
    reject('wrong_job_binding',lambda:r.outer({'job':str(fixture),'admitted_plan':str(r.gpu.AP),'manifest':'unused'}))
    reject('wrong_arm',lambda:r.child('retain',{}, {}, {}))
    require_warm={'before':{'bytes':old['checkpoint_identity']['bytes']},'after':{'bytes':old['checkpoint_identity']['bytes'],'pages':100,'resident_pages':99,'all_pages_resident':False},
                  'bytes_read':old['checkpoint_identity']['bytes'],'wall_seconds':1,'scope':'synthetic negative only'}
    reject('incomplete_warm_residency',lambda:r.conditioning(require_warm,old))
    cli={}
    binder=r.HERE/'sft31_row_only_cached6_pair_readout_bind_resume_20261009_v1.py'
    for path in (Path(r.__file__),binder):
        call=subprocess.run([sys.executable,str(path)],check=True,capture_output=True,text=True,timeout=10)
        cli[path.name]=json.loads(call.stdout);r.require(cli[path.name]['default_off'] is True and cli[path.name]['GPU_calls']==0,'Actual default-off CLI')
    host=r.HERE/'e2b-next-TRAIN27-source-overlay-proof-host-contention-note-resume-20261009-v1.json'
    sources={str(p):r.sha(p) for p in (Path(__file__).resolve(),Path(r.__file__),binder,Path(r.stats.__file__),Path(r.stats.v1.__file__),Path(r.gpu.__file__),r.gpu.PREP,r.gpu.AP,
                                     r.HERE/'sft31-row-only-cached6-pair-resume-20261009-root-independent-review-v1.json',host)}
    # The active pair's existing source hashes are metadata here; defer their
    # current/archive rehash and all binary exports until its actual closure.
    sources.update(actual['source_sha256'])
    proof=dict(schema='loader_pair_CPU_reader_source_metadata_proof_v1',status='SMALL_RETAINED_METADATA_AND_SOURCE_ADAPTER_CONTRACTS_PASS',
        started_utc=started,finished_utc=datetime.now(timezone.utc).isoformat(),negative_rejections=rejected,default_off_actual_CLI=cli,
        reused_protocol=verified,helper_source_inverses='Only derive_protocol archive_root and verify_export worker_path storage seams differ; statistical/body inverses enforced at import.',
        real_metadata_fixture=str(fixture),fixture_metadata_SHA256={str(fixture/n):r.sha(fixture/n) for n in ('job.json','launch.json','receipt.json','worker/result.json','worker/quality.json')},
        deferred_until_GPU_pair_closes=['full source/archive hash sweep','binary adapter/Adam/gradient export verification','original10000draw bootstrap evaluations','actual bound-pair readout'],
        resources=dict(CPU_affinity=sorted(os.sched_getaffinity(0)),math_threads=1,wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                       RLIMIT_AS_bytes=list(resource.getrlimit(resource.RLIMIT_AS)),framework_imports=0,GPU_calls=0,training_calls=0,model_weight_reads=0,tensor_file_reads=0,archive_sweep_bytes=0,queue_mutations=0,service_mutations=0,
                       scope='Small retained JSON and one archived training-fixture JSON only; no model/tensor reads, large source/archive sweep or bootstrap during the controlled pair.'))
    r.require(proof['resources']['wall_seconds']<=300 and proof['resources']['peak_RSS_bytes']<=2**30 and not any(x in sys.modules for x in ('torch','transformers','vllm')), 'Bounded no-framework source work')
    proof_path=r.HERE/(r.STEM+'source-proof-'+r.VERSION+'.json');r.write(proof_path,proof);sources[str(proof_path)]=r.sha(proof_path)
    prep=dict(schema='held_actual_atomic_loader_pair_CPU_readout_preparation_v1',prepared_utc=datetime.now(timezone.utc).isoformat(),default_off=True,dispatch_allowed=False,
        source_sha256=sources,expected_GPU_job=str(r.PAIR),expected_GPU_AP=str(r.gpu.AP),operation=None,actual_outputs=None,concurrent_host_work=None,expected_result=str(r.RESULT),
        CPU_budget=dict(cpu_threads=1,worker_threads=1,max_ram_gib=1,reader_seconds=180,queue_seconds=220),
        qualification='Unchanged original44-task23-repository paired95%/.01,10000draws/seed7. Controlvs historical; candidatevs freshcontrolandhistorical. Exact initializerstate reused only; no whole-training numerical or broader qualification inferred.',
        performance='Always provisional in this readout because known host work requires a separate root assessment; quality_qualified remains separate. Keep wholechild, loop,outerpair,conditioning and boardenergy scopes separate.',
        binding='After actual pair closes, binder requires exact outerjob/AP/MF and both complete arms plus pinned hostwork note. Outputs are SHA-bound in actual_outputs; binary tensor files are not duplicated into CPU source archives. Bound metadata/source closure gets root review overlay; no future result invented.')
    r.write(r.PREP,prep)
    template=dict(label='sft31_row_only_cached6_matched_pair_CPU_readout_resume_20261009_v1',kind='cpu',gpus=[],
        command=[str(r.ROOT/'benchmarks/.venv/bin/python'),str(Path(r.__file__)),'--run','--plan',str(r.AP),'--output',str(r.RESULT)],
        cpu_threads=1,worker_threads=1,max_ram_gib=1,timeout_seconds=220,default_off=True,dispatch_allowed=False,
        environment={},decision='Independently qualify actual six-update loader-pair quality and retain comparable scoped provisional performance after closure.',
        hold_reason='Actual closed GPU pair/binder and root CPU source/resource admission required.',source_sha256={**sources,str(r.PREP):r.sha(r.PREP)})
    target=r.HERE/(r.STEM+'manifest-preparation-'+r.VERSION+'.json');r.write(target,template)
    sys.path.insert(0,str(r.HERE.parent))
    from gpu_queue import validate
    validate(template,verify_sources=False)
    guide=dict(preparation={'path':str(r.PREP),'sha256':r.sha(r.PREP)},manifest={'path':str(target),'sha256':r.sha(target)},source_proof={'path':str(proof_path),'sha256':r.sha(proof_path)},
        binder=str(binder),bind_after_closure=[str(r.ROOT/'benchmarks/.venv/bin/python'),str(binder),'--bind','--job',str(r.PAIR),'--admitted-plan',str(r.gpu.AP),'--manifest',str(r.HERE/'sft31-row-only-cached6-pair-resume-20261009-manifest-admitted-v1.json'),'--host-work',str(host)],
        expected_bound_preparation=str(r.BOUND),expected_bound_manifest=str(r.HERE/(r.STEM+'manifest-bound-preparation-'+r.VERSION+'.json')),
        admission='Root flips only default_off/dispatch_allowed, adds root_source_admission={path,sha256}; AP sourceclosure=BOUNDsources+BOUNDpin+CPUrootreviewpin. MFsourceclosure=APsources+APpin; hold_reason=null. Run actual reader.admission(AP) and gpu_queue.validate(MF) after real binding.',
        validation_limit='Real metadata/source checks earned; future pair outputs remain unknown. No final tensors/bootstrap/actual lease output validation performed before closure.',
        dashboard='Compact performance.control/candidate, actual_whole_queue_wall=wholechild per arm, quality_qualified separately from performance_qualified=false. Qualification time is actual CPU receipt; root catalog must explicitly join actual decision.')
    path=r.HERE/(r.STEM+'root-admission-guide-'+r.VERSION+'.json');r.write(path,guide)
    print(json.dumps(guide))


if __name__=='__main__':main()
