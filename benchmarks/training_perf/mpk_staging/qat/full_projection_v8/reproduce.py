"""Source-bound minimal full-QAT lowering blocker, no compiler or device imports."""
from pathlib import Path
import hashlib,json,struct
from native_plan import NATIVE,plan,require_current_MPK_support
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
PREP=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/qat/full_projection_v8'
if __name__=='__main__':
    cases=[]
    for sms in (128,170):
        p=plan(5376,21504,sms)
        try:require_current_MPK_support(p)
        except NotImplementedError as error:blocker=str(error)
        else:raise AssertionError('Full native task unexpectedly declared implemented')
        cases.append(dict(native_SMS_parameter=sms,hardware_query_performed=False,dispatch_metadata_observed=False,selected=p['config'],first_output_tile_reduction=p['reductions'][0],blocker=blocker))
        (PREP/f'native_plan_N5376_K21504_sms{sms}.json').write_text(json.dumps(p,indent=2)+'\n')
    f32=lambda x:struct.unpack('<f',struct.pack('<f',x))[0]
    # Each partial is FP32 exactly; this demonstrates topology cannot be waived.
    a,b,c=2.**25,-2.**25,1.
    sources=[NATIVE/n for n in ('marlin.cu','marlin_template.h','gptq_marlin_repack.cu','generate_kernels.py','dequant.h','marlin_mma.h')]
    sources+=[ROOT/'benchmarks/training_perf/mpk_staging/qat/representation.py',ROOT/'benchmarks/training_perf/mpk_staging/qat/model_graph_v6/graph.py',Path(__file__)]
    result=dict(CPU_only=True,Torch_imports=0,CUDA_imports=0,checkpoint_payload_bytes_read=0,cases=cases,
        FP32_topology_fixture=dict(lowK_partial=a,middleK_partial=b,highK_partial=c,forward_K=f32(f32(a+b)+c),native_reverse_slice_order=f32(a+f32(b+c)),scope='Representable partialsum fixture only; not actual native GPU numerical output or retained model input'),
        missing_operation='Full original native Marlin BF16/uint4b8/group32 compute + original CTA warp reduction + native virtualCTA stripe and orderedFP32 C_tmp reduction/output cast in persistent runtime',
        native_source_locations={'native_dispatch':'marlin.cu:76-83,201-237,339-350,360-407','group_BF16_scale':'marlin_template.h:1072-1073','CTA_FP32_reduction':'marlin_template.h:1202-1255','global_FP32_reduction':'marlin_template.h:1378-1417,1763-1786','stripe_indices':'marlin_template.h:352-487','repacking':'gptq_marlin_repack.cu:110-144'},source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (PREP/'blocker_reproduction.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
