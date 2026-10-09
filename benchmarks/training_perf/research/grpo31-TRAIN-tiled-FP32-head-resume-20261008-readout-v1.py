"""Strict retained-reference readout for the FP32 head chunk memory screen."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='grpo31-TRAIN-tiled-FP32-head-resume-20261008'
HELD=HERE/(PREFIX+'-CPU-preparation-v2.json')
ACTUAL=HERE/(PREFIX+'-CPU-admitted-plan-v2.json')
ARCHIVE_SOURCE=HERE/'grpo31-TRAIN-local-head-boundary-resume-20261008-readout-v1.py'
ARCHIVE_SHA='37ffd3f383c6d3840a4eba1599b5111957e3f61fe9d5748bbc28f9489baac66c'
VARIANTS=('whole_FP32_control','tiled_FP32_candidate')
THRESHOLDS=dict(relative_L2=.005,cosine_min=.99998,max_abs_over_RMS_original_diagnostic=.05,selected_logprob_abs_nats=.02)


def archive_helpers():
    if hashlib.sha256(ARCHIVE_SOURCE.read_bytes()).hexdigest()!=ARCHIVE_SHA:
        raise ValueError('Original strict archive/math helper changed')
    spec=importlib.util.spec_from_file_location('_grpo31_tiled_original_archive',ARCHIVE_SOURCE)
    old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
    tree=ast.parse(ARCHIVE_SOURCE.read_text())
    node=copy.deepcopy(next(item for item in tree.body if isinstance(item,ast.FunctionDef) and item.name=='archive'))
    stop=next(index for index,item in enumerate(node.body) if ast.unparse(item)=="actual = read(pinned(plan['actual_capture']))")
    node.name='strict_closed_GPU_prefix';node.body=node.body[:stop+1]
    node.body+=ast.parse('return actual,gpu,job_path,review').body
    # Reuse the original closed-job/source/geometry checks before payload math;
    # only the following tensor schema belongs to this fresh chunk operation.
    namespace=dict(old.__dict__);exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__,'exec'),namespace)
    return old,namespace['strict_closed_GPU_prefix']


def archive(plan,old,prefix):
    actual,gpu,job_path,review=prefix(plan);require=old.require
    require(actual['schema']=='grpo31_tiled_FP32_head_actual_chunk_screen_v1'
        and actual['status']=='ACTUAL_TILED_FP32_HEAD_CHUNKS_CAPTURED'
        and actual['actual_native_capture']==gpu['actual_capture']
        and actual['actual_reference_vectors']==gpu['actual_reference_vectors']
        and actual['original_selected_logprobs_source_unchanged'] is True
        and actual['original_chunk_size']==128 and actual['incoming_selected_logprob_gradient']==1.
        and actual['vocabulary_tile']==2048 and actual['persistent_BF16_head_bytes']==2818572288
        and actual['persistent_FP32_candidate_head_bytes']==0
        and actual['maximum_transient_FP32_candidate_weight_tile_bytes']==44040192
        and actual['constant_head_original_BF16_storage_preserved'] is True
        and actual['FP32_head_TF32_allowed'] is False and actual['BF16_reduced_precision_reduction_allowed'] is False
        and actual['wall_seconds']<=120
        and actual['LLM_engine_loads']==actual['HTTP_requests']==actual['new_rollouts']==actual['optimizer_steps']==0,
        'Actual bounded FP32 chunk operation only')
    lease=actual['queue_lease']
    locks={str(ROOT/'grpo_workstation_lab/orchestration/lease.lock'),
       str(ROOT/'grpo_workstation_lab/orchestration/gpu-leases'/(plan['gpu_uuid']+'.lock'))}
    require(lease['job_sha256']==old.sha(job_path/'job.json')
      and lease['plan_sha256']==plan['GPU_admitted_plan']['sha256']
      and set(lease['inherited_locks'])==locks and len(set(lease['inherited_locks'].values()))==2
      and all(type(fd) is int and fd>=0 for fd in lease['inherited_locks'].values()),'Actual original inherited lease witness')
    require([(item['batch_size'],item['variant']) for item in actual['batches']]
      ==[(count,variant) for count in (2,128) for variant in VARIANTS],'All prescribed chunks once')
    for item in actual['batches']:
        count=item['batch_size'];require(item['action_row_assignment']==[0,109]*(count//2)
          and item['repeated_retained_rows']==(count!=2) and item['original_head_calls']==2
          and 0<item['GPU_baseline_allocated_bytes']<=item['GPU_peak_allocated_bytes']<=12288*2**20,
          'Actual fixed row identities/checkpoint/memory cap')
        trace=item['trace']
        if item['variant']==VARIANTS[1]:
            require([entry['phase'] for entry in trace]==['forward','forward','backward']
              and len({entry['saved_weight_storage'] for entry in trace})==1
              and all(entry.get('saved_FP32_weight_tiles',0)==0 for entry in trace)
              and all(entry.get('maximum_FP32_weight_tile_bytes',44040192)==44040192 for entry in trace)
              and trace[-1]['accumulation_dtype']==trace[-1]['returned_gradient_dtype']=='torch.float32',
              'Actual BF16 alias/FP32 tile/VJP trace')
        else:require(not trace,'Whole FP32 control route')
        payload=old.pinned(item['payload']);require(payload.parent==job_path/'worker'
          and payload.stat().st_size<=8*2**20,'Bounded actual payload path')
        header,offset=old.tensor_header(payload)
        expected={'hidden_BF16':('BF16',[count,5376]),'gH_BF16':('BF16',[count,5376]),
          'selected_logprob_FP32':('F32',[count]),'first_two_pre_logits_FP32':('F32',[2,262144])}
        require(set(header)-{'__metadata__'}==set(expected),'Exact actual chunk tensors')
        for name,(dtype,shape) in expected.items():
            value=header[name];require(value['dtype']==dtype and value['shape']==shape
              and 0<=value['data_offsets'][0]<value['data_offsets'][1]
              and offset+value['data_offsets'][1]<=payload.stat().st_size,'Actual represented tensor geometry')
    for item in actual['local_import_inventory']:
        require(gpu['source_sha256'].get(item['path'])==item['sha256']==old.sha(item['path']),'Actual GPU imports pinned')
    return actual,dict(job=dict(path=str(job_path/'job.json'),sha256=old.sha(job_path/'job.json')),
        launch=dict(path=str(job_path/'launch.json'),sha256=old.sha(job_path/'launch.json')),
        receipt=dict(path=str(job_path/'receipt.json'),sha256=old.sha(job_path/'receipt.json')),
        GPU_root_review=dict(path=str(review),sha256=old.sha(review)))


def run(path,output):
    began=time.monotonic();old,prefix=archive_helpers();require=old.require
    plan=old.read(path);held=old.read(HELD)
    require(path.resolve()==ACTUAL and plan['default_off'] is False and plan['dispatch_admitted'] is True
      and plan['root_authorized_once'] is True and set(plan)-set(held)=={'root_source_admission','actual_capture'},
      'Exact prospective root CPU admission')
    for key,value in held.items():
        if key not in ('default_off','dispatch_admitted','root_authorized_once','source_sha256'):
            require(plan[key]==value,'Protected CPU field: '+key)
    wanted={**held['source_sha256'],str(HELD):old.sha(HELD),
      **{plan[key]['path']:plan[key]['sha256'] for key in ('root_source_admission','actual_capture')}}
    require(plan['source_sha256']==wanted and plan['thresholds']==THRESHOLDS,'Original closure/thresholds')
    for name,digest in wanted.items():require(old.sha(name)==digest,'CPU source changed: '+name)
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('OPENBLAS_NUM_THREADS')=='2'
      and 1<=len(os.sched_getaffinity(0))<=2 and output.resolve().parent==HERE and not output.exists(),
      'Bounded allocated CPU-only readout')
    actual,evidence=archive(plan,old,prefix)
    require(old.sha(old.READER)==old.READER_SHA,'Original FP64 metric helpers')
    spec=importlib.util.spec_from_file_location('_grpo31_tiled_original_FP64',old.READER)
    reader=importlib.util.module_from_spec(spec);sys.modules[spec.name]=reader;spec.loader.exec_module(reader)
    old.inventory(wanted)
    resource.setrlimit(resource.RLIMIT_AS,(2**31,2**31))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Tiled head CPU120s')));signal.alarm(120)
    import numpy as np
    native=old.read(old.pinned(actual['actual_native_capture']))
    vectors=np.load(old.pinned(plan['reference_vectors']),allow_pickle=False);rows=[]
    for batch in actual['batches']:
        count=batch['batch_size'];payload=batch['payload']['path']
        hidden=reader.tensor(payload,'hidden_BF16',np).reshape(count,5376)
        gradient=reader.tensor(payload,'gH_BF16',np).reshape(count,5376)
        scores=reader.tensor(payload,'selected_logprob_FP32',np).reshape(count)
        pre=reader.tensor(payload,'first_two_pre_logits_FP32',np).reshape(2,262144)
        require(all(np.isfinite(value).all() for value in (hidden,gradient,scores,pre)),'Finite actual chunk values')
        for slot,action in enumerate((0,109)):
            name='action_'+str(action)+'_';indices=np.arange(slot,count,2)
            reference_hidden=vectors[name+'hidden_BF16'].reshape(1,5376)
            require(np.array_equal(hidden[indices],np.repeat(reference_hidden,len(indices),axis=0)),
              'Every row uses its fixed captured represented hidden')
            ideal_gradient=vectors[name+'ideal_FP64_gH'].reshape(1,5376)
            expanded=np.repeat(ideal_gradient,len(indices),axis=0)
            metrics=reader.metrics(gradient[indices].reshape(-1),expanded.reshape(-1),np)
            capped=vectors[name+'ideal_capped_FP64']
            token=next(item['selected_token_id'] for item in native['rows'] if item['action_index']==action)
            ideal_score=float(capped[token]-capped.max()-np.log(np.exp(capped-capped.max()).sum()))
            score_error=float(np.abs(scores[indices]-ideal_score).max())
            rows.append(dict(batch_size=count,variant=batch['variant'],action_index=action,
              repeated_row_count=len(indices),gH_vs_ideal=metrics,
              first_pre_vs_ideal=reader.metrics(pre[slot],vectors[name+'ideal_logits_FP64'],np),
              BF16_gH_rounding_floor=reader.metrics(vectors[name+'ideal_gH_BF16_floor_gH'],vectors[name+'ideal_FP64_gH'],np),
              selected_logprob_max_abs_nats=score_error,local_gradient_and_score_pass=
              metrics['original_L2_cosine_diagnostic_pass'] and score_error<=.02))
    vectors.close()
    report=dict(schema='grpo31_tiled_FP32_head_retained_reference_readout_v1',
      status='ACTUAL_TILED_FP32_HEAD_REFERENCE_COMPARISON_REPORTED',actual_capture=plan['actual_capture'],
      archive_evidence=evidence,reference_vectors=plan['reference_vectors'],rows=rows,
      actual_chunk_cost=[{key:value for key,value in item.items() if key not in ('payload','trace','action_row_assignment')}
          for item in actual['batches']],head_stream_passes=0,new_FP64_head_passes=0,
      derivative_convention='Standard real linear/tanh/logsoftmax on represented BF16 operands with identity cast VJP; no literal rounding derivative claim.',
      whole_policy_native_derivative_qualified=False,real32768_backward_fit_qualified=False,
      quality_qualified=False,optimizer_steps=0,automatic_qualification=False,
      original_thresholds=THRESHOLDS,CPU_affinity=sorted(os.sched_getaffinity(0)),
      AS_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
      peak_RSS_bytes=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024,
      local_import_inventory=old.inventory(wanted),wall_seconds=time.monotonic()-began)
    require(report['wall_seconds']<=120 and report['peak_RSS_bytes']<=512*2**20,'Actual readout cap')
    with output.open('x') as stream:json.dump(report,stream,sort_keys=True,allow_nan=False);stream.write('\n')
    signal.alarm(0);print(json.dumps(dict(status=report['status'],wall_seconds=report['wall_seconds'])))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('DEFAULT_OFF');return
    if args.plan is None or args.output is None:raise ValueError('Exact CPU plan/output required')
    run(args.plan,args.output)


if __name__=='__main__':main()
