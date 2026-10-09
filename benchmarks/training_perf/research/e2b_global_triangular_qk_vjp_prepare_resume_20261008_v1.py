"""Source-only held full attention/native-VJP screen on earned all8 inputs."""
import ast
import copy
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(HERE))
import e2b_global_triangular_qk_vjp_operation_resume_20261008_v1 as worker
require,sha,read,write=worker.require,worker.sha,worker.read,worker.write
STEM='e2b_global_triangular_qk_vjp_'
AUDIT=HERE/'e2b_global_triangular_qk_independent_readout_result_resume_20261008_v1.json'
PROOF=HERE/(STEM+'source_proof_resume_20261008_v1.json')


def ref(path):return dict(path=str(path),sha256=sha(path))


def prepare():
    began=time.monotonic();require(os.environ.get('CUDA_VISIBLE_DEVICES','')=='' and os.sched_getaffinity(0)=={44},'Source-only emptyCUDA CPU44 required')
    require(not PROOF.exists(),'New immutable proof required')
    audit=read(AUDIT);require(audit['status']=='ACTUAL_ALL8_ACTIVE_QK_AND_SOURCE_PASS' and audit['all8_candidate_active_QK_strict_pass']
        and audit['all8_active_native_candidate_BF16_exact_diagnostic'],'Earned all8 active equality permits minimal native-frame branch')
    before,after=worker.attention_source();compile(after,'original-attention-QK-seam','exec')
    raw=Path(worker.__file__).read_text();tree=ast.parse(raw)
    substitute=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='SubstituteScores')
    require(ast.unparse(substitute.body[0].body[0])=='return selected_scores' and ast.unparse(substitute.body[1].body[0])=='return (incoming, None)',
        'Exact candidate forward and native-score-only backward identity required')
    proof=dict(status='SOURCE_ONLY_FULL_NATIVE_ATTENTION_VJP_PACKET_READY',earned_QK_audit=ref(AUDIT),
        original_entire_attention_frame_inverse_exact=True,exact_candidate_score_return_no_additive_identity=True,
        backward_to_original_native_QK_graph_only=True,original_softmax_AV_and_shared_KV_reduction_source_unchanged=True,
        old_fixture_training_owner_source_gap_retained=True,new_reference_GEMMs=0,
        branch='Reuse original full raw QK F64 references. Compare full Y/gQ/sharedgK/sharedgV and dScore against unchanged native attention frame. If any affected bytes change, retain arrays and require subsequent full FP64 VJP; no hash disqualification or tolerance relaxation.',
        whole48_material_budget=dict(native_QK_rank1_kernel_sum_ms=69.678904,native_QK_rank4_kernel_sum_ms=95.769084,
            original48_loop_seconds=71.64672236400656,original48_mean_update_seconds=1.4926400492501368,
            gross_kernel_removal_fraction_rank1=.069678904/1.4926400492501368,gross_kernel_removal_fraction_rank4=.095769084/1.4926400492501368,
            measured_one_fixture_operation_ratio=audit['ratio_to_native'],
            uniform_ratio_assumption_only_rank1_48_saving_seconds=48*.069678904*(1-audit['ratio_to_native']),
            uniform_ratio_assumption_only_rank4_48_saving_seconds=48*.095769084*(1-audit['ratio_to_native']),
            actual_full48_critical_path_bound_established=False,SM89_gain_earned=False,
            caveat='One T7436 SM120 operation ratio and profiled kernel sums do not establish actual full48 savings: 36 varying lengths, six ranks, SM89 and communication overlap remain. Numerical-only full-VJP worker retains native forward graph and is not a training performance implementation.'),
        payload_bytes_read_or_hashed=0,GPU_framework_imports_or_calls=0,
        CPU=dict(affinity=[44],math_threads=1,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,AS_cap_bytes=128*2**20))
    write(PROOF,proof)
    base=read(HERE/'e2b_global_triangular_qk_preparation_resume_20261008_v2.json')
    sources={**base['source_sha256'],str(Path(worker.__file__)):sha(worker.__file__),str(Path(__file__).resolve()):sha(__file__),str(PROOF):sha(PROOF),str(AUDIT):sha(AUDIT)}
    for path in [HERE.parent/'softmax_backward.py',HERE.parent/'fused_softmax.py']:sources[str(path)]=sha(path)
    refs=[next(row for row in audit['retained_arrays'] if Path(row['path']).name==f'head{head}-QK-reference64.npy') for head in range(8)]
    packets=[]
    for index,uuid,cap in [(1,'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',[12,0]),(4,'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c',[8,9])]:
        prep_path=HERE/(STEM+f'preparation_gpu{index}_resume_20261008_v1.json');mf_path=HERE/(STEM+f'manifest_preparation_gpu{index}_resume_20261008_v1.json');ap=HERE/(STEM+f'admitted_plan_gpu{index}_resume_20261008_v1.json')
        require(not prep_path.exists() and not mf_path.exists(),'New immutable GPU packet required')
        prep=copy.deepcopy(base);prep.update(schema='e2b_global_triangular_QK_whole_VJP_preparation_v1',worker=str(Path(worker.__file__)),worker_sha256=sha(worker.__file__),
            preparation=str(prep_path),fixture_sha256=audit['fixture']['sha256'],QK_references=refs,
            hold_reason='Root source/live-owner admission after independent all8 QK audit; same represented-input complete attention native-backward numerical diagnostic',
            source_sha256=sources,resource=dict(physical_GPU=index,UUID=uuid,capability=cap,cpu_threads=1,math_threads=1,max_GPU_MiB=12288,max_RAM_GiB=16,worker_seconds=180,queue_seconds=210,max_retained_bytes=512*2**20),
            cost_decision='Full all8 actual attention Y/gQ/sharedgK/sharedgV and native incoming dScore regression, original autograd QK backward retained unchanged. Reuse eight saved QK F64 references; no fresh reference GEMM or numerical-only whole-attention speed claim. Arithmetic-changing full frame remains held for full FP64 VJP.')
        write(prep_path,prep)
        mf=dict(label=f'e2b_global_triangular_QK_whole_VJP_resume_20261008_gpu{index}_v1',gpus=[index],kind='diagnostic',
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--run','--plan',str(ap),'--output','{output}'],
            cpu_threads=1,worker_threads=1,max_gpu_memory_mib={str(index):12288},max_ram_gib=16,timeout_seconds=210,environment={},diagnostic_timing=True,
            default_off=True,dispatch_allowed=False,hold_reason=prep['hold_reason'],decision=prep['cost_decision'],source_sha256={**sources,str(prep_path):sha(prep_path)})
        write(mf_path,mf);packets.append(dict(physical_GPU=index,preparation=ref(prep_path),manifest=ref(mf_path),proposed_AP=str(ap)))
    require(not any(n in sys.modules for n in ('torch','numpy','triton','safetensors')),'Source prep imported framework')
    print(json.dumps(dict(packets=packets,proof=ref(PROOF),CPU_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        prospective_source_archive_bytes=sum(Path(p).stat().st_size for p in sources))))


if __name__=='__main__':prepare()
