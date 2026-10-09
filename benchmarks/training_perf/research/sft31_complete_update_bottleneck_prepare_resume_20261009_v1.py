"""Source-only held scalar-analysis packet; never reads a trace/model tensor."""
import ast
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import time

HERE=Path(__file__).parent.resolve();ROOT=HERE.parents[2]
STEM='sft31-complete-update-bottleneck-resume-20261009-'
PROFILE='sft31-native-packed-backward-resume-20261008-host-layout-critical-profile-'
started=time.monotonic()
assert os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
assert resource.getrlimit(resource.RLIMIT_AS)[0]<=128*2**20


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


reader=HERE/'sft31_complete_update_bottleneck_reader_resume_20261009_v1.py'
tree=ast.parse(reader.read_text());compile(tree,str(reader),'exec')
functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('require','summarize','endpoint_summary')]
qualification='7565401e3326bec075edad579767bf8f8ff92b37c3fe0298faae9d4fb09d04af'
scope={'Counter':Counter,'GPU_QUALIFIED_SHA':qualification}
exec(compile(ast.Module(body=functions,type_ignores=[]),'original-scalar-functions','exec'),scope)
fixture={'status':'QUALIFIED_SINGLE_RANK_COMPLETE_UPDATE_TRACE_ASSESSED','rank':0,'qualification_SHA':qualification,
    'timeline':{'GPU_busy_union_us':8.,'GPU_idle_union_us':2.,'complete_update_trace_us':10.,'GPU_compute_union_us':6.,'GPU_NCCL_union_us':7.,'GPU_copy_memset_union_us':4.},
    'source_profile':{'coverage':{'target':.95,'temporal_only_promotion':False,'verified_alternative_gate_pass':False,'old_strict_same_thread_gate_pass':False},
    'groups':[{'module_class':'Gemma4TextModel','phase':'forward','module_name':'model','kernel_name':'ncclAllGather','CUDA_duration_us':7.,'count':60},
        {'module_class':'Linear','phase':'forward','module_name':'lm_head','kernel_name':'gemm','CUDA_duration_us':6.,'count':1}],
    'unknown_kernel_counts':{'missing_source':1},'unknown_kernel_duration_us':{'missing_source':2.},'CPU_launch_and_wait_diagnostics':[]},
    'raw_event_counts':{},'useful_FLOPs':1000,'logical_packed_H2D_input_bytes':100,'raw_copy_bytes_known':300,'raw_copy_bytes_unknown_event_count':2}
assessed=scope['summarize'](fixture)
assert assessed['causal_class_ranking_qualified'] is False and assessed['timeline']['GPU_busy_union_us']==8.
assert assessed['attributed_NCCL_counts']=={'ncclAllGather':60} and assessed['attributed_head_kernel_sum_us']==6.
assert assessed['logical_packed_H2D_input_bytes']==100 and assessed['raw_copy_bytes_known']==300
negative=copy.deepcopy(fixture);negative['qualification_SHA']='not-earned'
try:scope['summarize'](negative)
except ValueError:pass
else:raise AssertionError('Unqualified profile accepted')
endpoint={'status':'PRESPECIFIED_SELECTED6_MAPPED8_ENDPOINTS_ASSESSED','quality_qualified':True,'arms':{},'stage_energy':{},'actual_training_loop':{},'actual_whole_queue_wall':{},'complete_child_board_intervals':{}}
for arm,setup in [('control',20.),('retain',30.)]:
    endpoint['arms'][arm]={'result':{'per_rank':[{'setup_energy':{'seconds':setup}}]},'ranks':[{'rows':[{'step_seconds':2.}]}]}
    endpoint['stage_energy'][arm]={'evaluation':{'initial':{'seconds':3.},'final':{'seconds':4.}}}
    endpoint['actual_training_loop'][arm]={'seconds':5.,'joules':10.};endpoint['actual_whole_queue_wall'][arm]=setup+2+7+5+1
    endpoint['complete_child_board_intervals'][arm]=[{'joules':20.}]
assert scope['endpoint_summary'](endpoint)['candidate_minus_control']['setup_seconds_maxrank']==10.
proof=HERE/(STEM+'source-proof-v1.json')
write(proof,{'status':'SCALAR_SCOPE_AND_SOURCE_PROOF_PASS','reader':{'path':str(reader),'sha256':sha(reader)},
    'fixtures':{'low_attribution_not_promoted':True,'overlapping_class_unions_not_added':True,'logical_and_raw_copy_bytes_separate':True,
        'wrong_qualification_rejected':True,'endpoint_decomposition_reconciles_synthetic_scope':True},
    'scope':'Source-only synthetic scalar tests; no actual profile/endpoint analysis, trace read, model/tensor data or framework import.',
    'schema_rationale':{'rank_bindings':'Only six actual C0 readout/result/AP byte identities are mutable at root admission.',
        'endpoint':'Earned endpoint metadata supplies whole-worker context without rescoring.',
        'producer_readers':'Mixed successful v4 and exact intersection-only v5 sources are fixed prospectively.'},
    'CPU':{'core':46,'math_threads':1,'AS_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],
        'VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'seconds':time.monotonic()-started,'GPU_calls':0,'framework_imports':0,'trace_reads':0}})
endpoint_path=HERE/'sft31-time-to-equivalent-quality-resume-20261008-readout-result-v1.json'
paths=[reader,Path(__file__).resolve(),proof,endpoint_path,
    HERE/'sft31_host_layout_critical_profile_resume_20261008_readout_v4.py',
    HERE/'sft31_host_layout_critical_profile_resume_20261008_readout_v5.py',
    HERE/(PROFILE+'readout-source-proof-v4.json'),HERE/(PROFILE+'readout-source-proof-v5.json'),
    HERE/'cut-cross-entropy-resume-20261009-applicability-decision-v2.json']
source={str(p):sha(p) for p in paths}
rank_results=[str(HERE/(PROFILE+f'rank{rank}-result-v{5 if rank in (2,4) else 4}.json')) for rank in range(6)]
rank_jobs=[str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/f'sft31_native_CPU_layout_critical_profile_rank{rank}_readout_resume_20261009_v{5 if rank in (2,4) else 4}') for rank in range(6)]
producer={str(rank):{'path':str(HERE/f'sft31_host_layout_critical_profile_resume_20261008_readout_v{5 if rank in (2,4) else 4}.py'),
    'sha256':sha(HERE/f'sft31_host_layout_critical_profile_resume_20261008_readout_v{5 if rank in (2,4) else 4}.py')} for rank in range(6)}
prep={'schema':'held_six_complete_update_scalar_analysis_v1','default_off':True,'dispatch_allowed':False,
    'reader':{'path':str(reader),'sha256':sha(reader)},'resources':{'CPU':1,'math_threads':1,'AS_bytes':256*2**20,'RSS_bytes':256*2**20,'worker_seconds':110,'outer_seconds':120,'disk_output_bytes':2*2**20,'GPU':[]},
    'endpoint':{'path':str(endpoint_path),'sha256':source[str(endpoint_path)]},'rank_results':rank_results,'rank_jobs':rank_jobs,
    'producer_readers':producer,'rank_bindings':None,'source_sha256':source}
prep_path=HERE/(STEM+'preparation-v1.json');write(prep_path,prep)
ap=HERE/(STEM+'admitted-plan-v1.json');output=HERE/(STEM+'result-v1.json')
manifest={'label':'sft31_complete_update_bottleneck_resume_20261009_v1','kind':'cpu','gpus':[],
    'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(reader),'--run','--plan',str(ap),'--output',str(output)],
    'cpu_threads':1,'worker_threads':1,'max_ram_gib':.5,'timeout_seconds':120,'environment':{},
    'default_off':True,'dispatch_allowed':False,'diagnostic_timing':True,
    'decision':'Analyze six earned scalar readouts only. Preserve failed attribution gates and overlap scope, identify material next bounded decision without hardware-limit or whole-pipeline-best claims.',
    'hold_reason':'Root latebinds actual C0 six scalar/receipt/AP identities and independently admits CPU source union.',
    'source_sha256':{**source,str(prep_path):sha(prep_path)}}
mf=HERE/(STEM+'manifest-v1.json');write(mf,manifest)
ready=HERE/(STEM+'ready-v1.json')
write(ready,{'status':'HELD_SIX_SCALAR_ANALYSIS_READY','preparation':{'path':str(prep_path),'sha256':sha(prep_path)},
    'manifest':{'path':str(mf),'sha256':sha(mf)},'reader':prep['reader'],'proof':{'path':str(proof),'sha256':sha(proof)},
    'root_binding':'Copy prep: default_off=false,dispatch_allowed=true; rank_bindings=[{rank,result:{path,sha256},job:{path,sha256},receipt:{path,sha256},producer_AP:{path,sha256}}] in rank order. producer_AP is actual job command --plan. Add root_source_admission={path,sha256}; AP source=prep source+prep pin+review pin+24 binding pins. MF source=AP source+AP pin, flags true/false as admitted. Protected fields and mixed reader/output paths remain exact.',
    'resources':prep['resources'],'output':str(output),'source_preparation_CPU':{'seconds':time.monotonic()-started,'VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}})
print(json.dumps({'ready':str(ready),'SHA':sha(ready),'preparation_SHA':sha(prep_path),'reader_SHA':sha(reader),'manifest_SHA':sha(mf)}))
