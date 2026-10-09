"""Seal exact actual two-architecture real-backward CPU audit, metadata only."""
import ast
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(HERE))
from e2b_global_triangular_qk_operation_resume_20261008_v2 import require,sha,read,write
STEM='e2b_global_triangular_qk_native_backward_'
READER=HERE/(STEM+'readout_resume_20261008_v2.py');PREP=HERE/(STEM+'readout_preparation_resume_20261008_v2.json')
MF=HERE/(STEM+'readout_manifest_preparation_resume_20261008_v2.json');AP=HERE/(STEM+'readout_admitted_plan_resume_20261008_v2.json')
PROOF=HERE/(STEM+'readout_source_proof_resume_20261008_v2.json');OUTPUT=HERE/(STEM+'independent_readout_result_resume_20261008_v2.json')
OLD=HERE/'e2b_global_triangular_qk_vjp_readout_resume_20261008_v1.py'


def ref(path):return dict(path=str(path),sha256=sha(path))


CHECK="""        ledger_link=r['retained_call_ledger'];ledger=pin(ledger_link)
        require(Path(ledger_link['path']).parent==job/'worker' and Path(ledger_link['path']).stat().st_size==ledger_link['bytes']
            and ledger['actual_ATen_call_ledger']==r['actual_ATen_call_ledger']
            and ledger['QK_backward_native_candidate_call_metadata']==r['QK_backward_native_candidate_call_metadata'], 'Actual retained call ledger differs')
        pairs={}
        for arm in ('native','candidate'):
            calls=[{k:v for k,v in row.items() if k not in ('arm','phase')} for row in ledger['actual_ATen_call_ledger']
                   if row['arm']==arm and row['phase']=='backward' and row['op']=='aten.bmm.default' and row.get('actual_dScore_operand')]
            require(len(calls)==2 and {row['actual_dScore_operand'] for row in calls}=={'A','B'}
                and calls==r['QK_backward_native_candidate_call_metadata'][arm], 'Exactly two actual incoming-gradient contraction roles required')
            pairs[arm]={('dQ' if row['actual_dScore_operand']=='A' else 'dK_transposed'):row for row in calls}
        counts={arm:sum(row['arm']==arm and row['phase']=='forward' and row['op']=='aten.bmm.default' for row in ledger['actual_ATen_call_ledger']) for arm in ('native','candidate')}
        require(pairs==r['QK_backward_metadata_paired_by_actual_dScore_role'] and pairs['native']==pairs['candidate']
            and counts==r['forward_BMM_counts']=={'native':2,'candidate':1}, 'Exact role-paired native backward and eliminated native forward QK required')
        timings=r['whole_attention_FW_plus_VJP_timing']
        for arm in ('native','candidate'):
            entry=timings[arm];samples=entry['samples_ms']
            require(len(samples)==3 and all(math.isfinite(x) and x>0 for x in samples) and entry['median_ms']==sorted(samples)[1]
                and entry['all_output_and_gradient_allocation_included'] is True and entry['dispatch_ledger_disabled'] is True, 'Actual allocation-inclusive timing contract differs')
        require(r['ratio_to_native']==timings['candidate']['median_ms']/timings['native']['median_ms']
            and r['full_F64_VJP_status']=='NOT_REQUIRED_FOR_EARNED_BYTE_PRESERVING_NATIVE_FRAME', 'Original same-represented-byte reference reuse differs')
"""


def main():
    began=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(128*2**20,128*2**20))
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={44},'EmptyCUDA/sourceCPU44 required')
    require(all(not p.exists() for p in (READER,PREP,MF,PROOF)),'New immutable actual CPU packet required')
    before=OLD.read_text()
    patches=[("r['native_forward_graph_retained_for_numerical_diagnostic'] is True","r['native_forward_graph_retained_for_numerical_diagnostic'] is False"),
        ("        for name,link in r['actual_owned_sources'].items():",CHECK+"        for name,link in r['actual_owned_sources'].items():"),
        ('native_forward_graph_retained_for_diagnostic=True,full_attention_VJP_qualified=False','native_forward_graph_retained_for_diagnostic=False,operation_fixture_VJP_bytes_verified=all(exact.values()),actual_native_backward_role_contract=pairs,whole_attention_FW_plus_VJP_timing=timings,ratio_to_native=r[\'ratio_to_native\'],full_attention_VJP_qualified=False'),
        ("'ACTUAL_NATIVE_FRAME_SOURCE_AND_ALL_OUTPUT_BYTES_PASS' if passed else 'ACTUAL_NATIVE_FRAME_OUTPUT_DIFFERENCE_RETAINED'","'ACTUAL_REAL_NATIVE_BACKWARD_SOURCE_AND_ALL_OUTPUT_BYTES_PASS' if passed else 'ACTUAL_REAL_NATIVE_BACKWARD_OUTPUT_DIFFERENCE_RETAINED'"),
        ('real_candidate_backward_implementation_qualified=False,full_attention_VJP_qualified=False','real_candidate_backward_implementation_qualified=passed,operation_fixture_native_equivalent_full_VJP_qualified=passed,current_training_source_qualified=False,full_attention_VJP_qualified=False')]
    after=before
    for old,new in patches:require(after.count(old)==1,'Unique actual reader seam required');after=after.replace(old,new)
    recovered=after
    for old,new in reversed(patches):require(recovered.count(new)==1,'Unique actual reader inverse required');recovered=recovered.replace(new,old)
    require(recovered==before,'All original source/archive/caps/output gates inverse required');ast.parse(after)
    with READER.open('x') as f:f.write(after)
    sources={str(READER):sha(READER),str(Path(__file__).resolve()):sha(__file__),str(OLD):sha(OLD)};operations=[]
    for index in (1,4):
        prep=HERE/(STEM+f'preparation_gpu{index}_resume_20261008_v2.json');ap=HERE/(STEM+f'admitted_plan_gpu{index}_resume_20261008_v2.json');mf=HERE/(STEM+f'manifest_gpu{index}_resume_20261008_v2.json')
        job=ROOT/f'benchmarks/results/training_perf/gpu_queue/jobs/e2b_global_triangular_QK_real_native_backward_resume_20261008_gpu{index}_v2';r=read(job/'worker/whole-vjp-result.json')
        require(read(job/'receipt.json')['exit_code']==0 and r['completed'] is True and r['full_frame_bytes_exact_diagnostic']==dict(Y=True,gQ=True,gK=True,gV=True),'Actual complete real backward result required')
        operations.append(dict(preparation=ref(prep),admitted_plan=ref(ap),manifest=ref(mf),job=str(job),result=ref(job/'worker/whole-vjp-result.json')))
        sources.update(read(ap)['source_sha256'])
        for p in (prep,ap,mf,job/'job.json',job/'launch.json',job/'receipt.json',job/'worker/whole-vjp-result.json',job/'worker/fixture-qualification.json'):sources[str(p)]=sha(p)
    audit=HERE/'e2b_global_triangular_qk_independent_readout_result_resume_20261008_v1.json'
    proof=dict(status='SOURCE_METADATA_ONLY_ACTUAL_REAL_BACKWARD_CPU_READY',original_reader=ref(OLD),new_reader=ref(READER),whole_source_inverse_exact=True,source_seams=len(patches),prospective_output_bytes=sum(x['bytes'] for op in operations for x in read(op['result']['path'])['retained_arrays']),operation_and_reference_payload_read_or_hashed=False,new_F64_GEMMs=0,
        original_earned_QK_ref_and_backward_source_reused=True,CPU=dict(affinity=[44],math_threads=1,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    write(PROOF,proof);sources[str(PROOF)]=sha(PROOF)
    prep=dict(schema='e2b_global_triangular_QK_real_backward_CPU_preparation_v2',default_off=True,dispatch_admitted=False,reader=str(READER),reader_sha256=sha(READER),hold_reason='Root allocates bounded actual source/archive/call-ledger/full-output independent CPU audit',qualified_QK_audit=ref(audit),operations=operations,proposed_CPU_output=str(OUTPUT),resources=dict(CPU=1,math_threads=1,AS_GiB=1,RSS_MiB=300,RAM_GiB=1,inner_seconds=120,queue_seconds=150),source_sha256=sources)
    write(PREP,prep)
    manifest=dict(label='e2b_global_triangular_QK_real_backward_independent_CPU_resume_20261008_v2',kind='cpu',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=1,timeout_seconds=150,environment={},default_off=True,dispatch_allowed=False,diagnostic_timing=True,hold_reason=prep['hold_reason'],decision='Audit both real candidate source/compiled binary/precision/resource closure, actual backward role ledger and saved Y/Q/sharedK/V bytes. Reuse unchanged numerical references; operation-fixture scope only, no current-training or whole-recipe promotion.',command=[str(ROOT/'benchmarks/.venv/bin/python'),str(READER),'--run','--plan',str(AP),'--output',str(OUTPUT)],source_sha256={**sources,str(PREP):sha(PREP)})
    write(MF,manifest);require(not any(n in sys.modules for n in ('torch','numpy','triton','safetensors')),'No framework imported')
    print(json.dumps(dict(preparation=ref(PREP),manifest=ref(MF),proof=ref(PROOF),sourcepins=len(sources),prospective_archive_bytes=sum(Path(p).stat().st_size for p in manifest['source_sha256']),CPU_seconds=time.monotonic()-began)))


if __name__=='__main__':main()
