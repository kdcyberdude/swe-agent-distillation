"""Close genuine BF16/F32 SFT utilization, numerical, counter and matched17 evidence."""
import argparse
import importlib.util
import inspect
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('balanced_evidence_parent',HERE/'small_sft_mixed_readout.py')
parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
require=parent.require
H=HERE/'research'


def shared_sources(manifest,training,paths):
    for path in paths:
        key=str(path)
        require(key in manifest['source_sha256'] and key in training['source_sha256']
                and manifest['source_sha256'][key]==training['source_sha256'][key],
                'Numerical and training arithmetic/transport source bytes agree: '+key)


def checked_metrics(comparison):
    for name,metric in comparison.items():
        gradient=name!='Y'
        require(metric['finite']and metric['passed']
          and 0<=metric['relative_L2']<=(.02 if gradient else .01)
          and 0<=metric['max_error_over_reference_peak']<=(.2 if gradient else .1),
          'Recorded numerical errors satisfy the original forward/VJP policy')
    return list(comparison.values())


def numerical(evidence,jobs,training):
    policy=dict(forward_relative_L2_max=.01,gradient_relative_L2_max=.02,
      forward_max_error_over_reference_peak=.1,gradient_max_error_over_reference_peak=.2)
    result={}
    head_batches=Path(training['command'][1]).name=='small_sft_util50_head_controller.py'
    for arch in ('sm89','sm120'):
        job=jobs/(f'small-sft-util50-head-workspace-{arch}-v1'if head_batches else f'small-sft-util50-workspace-{arch}-v2');manifest,_,_=evidence.job(job)
        op=evidence.read(job/'worker/result.json');tile=(4 if arch=='sm89'else 1)if head_batches else(2 if arch=='sm89'else 4)
        paths=[HERE/'small_sft_score_attention.py',HERE/'small_sft_bmm_attention.py']+[H/n for n in
          ('small_sft50_stream_attention.py','small_sft50_cached_scheduled_attention.py','small_sft50_bf16_stream_forward.py','small_sft_util50_score_tiles.py','small_sft_util50_score_workspace.py')]
        if head_batches:paths.append(H/'small_sft_util50_head_workspace.py')
        shared_sources(manifest,training,paths)
        libraries=[Path(p)for p in manifest['source_sha256']if p.endswith('/nvidia/cu13/lib/libcublas.so.13')]
        require(len(libraries)==1,'Exact cuBLAS library pin');shared_sources(manifest,training,libraries)
        require(all(op['policy'][k]==v for k,v in policy.items()) and op['passed'] and tile in op['passed_tiles'] and op['length']>=32000,'Original full32K attention FP32 gates')
        metrics=[m for label in ('native_vs_FP32',str(tile)+'_vs_FP32')for m in checked_metrics(op['comparisons'][label])]
        require(set(op['comparisons'][str(tile)+'_vs_FP32'])=={'Y','dQ','dK','dV'} and all(m['passed']and m['finite']for m in metrics),'All original attention outputs and VJPs')
        require(op['GPU_UUID']in[parent.base.UUIDS[i]for i in ((2,3,4)if arch=='sm89'else(0,1,5))],'Actual attention GPU architecture')
        result[arch]=dict(attention_maximum_relative_L2=max(m['relative_L2']for m in metrics),
          heads_per_backward_batch=(4 if arch=='sm89'else 1)if head_batches else(2 if arch=='sm89'else 1))
        job=jobs/f'small-sft-util50-ple-{arch}-v1';manifest,_,_=evidence.job(job);ple=evidence.read(job/'worker/result.json')
        shared_sources(manifest,training,[H/'small_sft_util50_ple_replay.py',HERE/'small_sft_rmsnorm.py'])
        require(ple['passed']and ple['exact_Y']and ple['exact_dX']and ple['tokens']>=32000,'Full32K native PLE replay Y/dX bit-exact')
        require(ple['GPU_UUID']in[parent.base.UUIDS[i]for i in ((2,3,4)if arch=='sm89'else(0,1,5))],'Actual PLE GPU architecture')
        result[arch]['PLE_replay_exact']=True
    job=jobs/'small-sft-util50-bank12-oracle-v1';manifest,_,_=evidence.job(job)
    shared_sources(manifest,training,[H/n for n in ('small_sft_util50_bf16_lean_epilogues.py','small_sft50_fused_gate.py','small_sft_util50_peer_bank.py','small_sft_util50_peer_remote_first.py','small_sft_util50_peer_mlp.py')])
    for rank in range(6):
        op=evidence.read(job/f'worker/rank{rank}.json');metrics=[]
        require(op['rank']==rank and op['GPU_UUID']==parent.base.UUIDS[rank]and op['passed']and op['peer']['rows']==12288 and set(op['cases'])=={'6144','12288'},'All six actual frozen-MLP GPU references')
        require(all(op['policy'][k]==v for k,v in policy.items()),'Original MLP FP32 tolerances')
        for case in op['cases'].values():
            require(case['passed']and case['logical_rows']>=32000 and case['offloaded_incoming_nonzero']>0 and case['returned_tail_nonzero']>0,'Full32K nonzero peer input VJP')
            for comparison in case['comparisons'].values():
                require(set(comparison)=={'Y','dX'},'Both frozen MLP output/input VJP')
                metrics.extend(checked_metrics(comparison))
        require(all(m['passed']and m['finite']for m in metrics),'All unchanged frozen MLP numerical gates')
        arch='sm89'if rank in (2,3,4)else'sm120'
        result[arch].setdefault('MLP_ranks',[]).append(dict(rank=rank,maximum_relative_L2=max(m['relative_L2']for m in metrics)))
    job=jobs/'small-sft-util50-mask-oracle-v1';manifest,_,_=evidence.job(job);masks=evidence.read(job/'worker/result.json')
    shared_sources(manifest,training,[H/'small_sft_util50_compact_mask.py'])
    require(masks['passed']and [c['tokens']for c in masks['cases']]==parent.base.TOKENS
      and all(c['passed']and c['exact_equal_to_original_HF_mask']and c['checkpoint_gradient_exact']for c in masks['cases']),
      'Every original HF mask bit and sparse checkpoint replay at all six document lengths')
    return result


def validate_extra(evidence,run,rank,updates):
    peer=evidence.read(run/f'rank{rank}.mlp-replay.json')['peer']
    source=rank in (2,3,4);count=35*(updates+1);rows=12288;size=rows*1536*2
    require(peer['rank']==rank and peer['partner']=={0:2,1:3,2:0,3:1,4:5,5:4}[rank]and peer['source']==source
      and peer['rows']==rows and peer['forwards']==peer['backwards']==count and peer['bytes']==0
      and peer['saved']==peer['reused']==(0 if source else count)and peer['max_bytes']==2*2**30
      and peer['peak_bytes']==(0 if source else 35*size)
      and peer['input_bank_count']==(0 if source else 35)and peer['input_bank_bytes']==(0 if source else 35*size)
      and peer['workspace_bytes']==peer['outbound_bytes']==size,'Exactly once bounded peer work and persistent communication storage')
    mask=evidence.read(run/f'rank{rank}.mask.json');tokens=parent.base.TOKENS[rank]
    pairs=512*513//2+(tokens-512)*512
    require(mask['calls']==updates+1 and mask['tokens']==tokens and mask['nnz']==pairs
      and mask['bytes']==4*(tokens+1)+5*pairs and mask['bytes']<=mask['max_bytes']==128*2**20
      and mask['logical_dense_bytes']==tokens*tokens and mask['layout']=='Exact boolean CSR causal512','Exact bounded masks for the original natural document')
    ple=evidence.read(run/f'rank{rank}.ple-replay.json')
    require(ple['calls']==updates+1 and ple['context_evaluations']==2*(updates+1)and ple['input_requires_grad'],
      'Same required native PLE forward/input VJP with exactly one replay')


def all_bf16_efficiency(bounds):
    return dict(scope='All useful matrix products use BF16 operands and FP32 accumulation. Precision-normalized and BF16-reference MFU coincide; recomputation and copies gain no useful-work credit.',
      whole_lower_pct=bounds['whole']['full_six_hardware']['MFU_lower_pct'],
      whole_upper_pct=bounds['whole']['full_six_hardware']['MFU_upper_pct'],
      minute_lower_pct=[w['full_six_hardware']['MFU_lower_pct']for w in bounds['windows']],
      minute_upper_pct=[w['full_six_hardware']['MFU_upper_pct']for w in bounds['windows']],useful_FP16_fraction=0.)


def validate_second_seed(evidence,jobs,candidate,label,training,first_initial):
    producer,_,_=evidence.job(jobs/label)
    command=producer['command']
    head_batches=Path(training['command'][1]).name=='small_sft_util50_head_controller.py'
    entry='small_sft_util50_head_seed11.py'if head_batches else'small_sft_util50_bank12_seed11.py'
    require(Path(command[command.index('--output')+1]).resolve()==candidate.parent.resolve()
      and any(Path(arg).name==entry for arg in command),'Exact second-seed training producer')
    report=evidence.read(candidate.parent/'result.json')
    initials={r['initial_adapter_sha256']for r in report['per_rank']}
    require(len(initials)==1 and first_initial not in initials and report['world_size']==6
      and report['inputs_sha256']==parent.base.INPUT_SHA and report['useful_model_training_flops_estimate']==parent.WORK
      and report['measured_loop']['updates']==17 and report['precision']=='BF16'and not report['diagnostic_timing'],
      'Distinct common initialization and the original matched17 workload')
    shared_sources(producer,training,[H/n for n in ('small_sft_util50_peer_bank.py','small_sft_util50_peer_bank_binding.py','small_sft_util50_bank12_binding.py',
      'small_sft_util50_bf16_lean_epilogues.py','small_sft_util50_compact_mask.py','small_sft_util50_ple_replay.py','small_sft_util50_score_workspace.py')])
    if head_batches:shared_sources(producer,training,[H/'small_sft_util50_head_workspace.py',H/'small_sft_util50_head_selected.py'])


record_source=inspect.getsource(parent.validate_records)
record_edits=[('3 * math.ceil(35 / group) + 2 if group in (1, 3) else 0','142 if group == 1 else 0'),
  ("observer['fine_observer_version'] == 3","observer['fine_observer_version'] == 4")]
record_changed=record_source
for before,after in record_edits:
    require(record_changed.count(before)==1,'Unique projection record validation seam')
    record_changed=record_changed.replace(before,after,1)
record_inverse=record_changed
for before,after in reversed(record_edits):record_inverse=record_inverse.replace(after,before,1)
require(record_inverse==record_source,'Exact projection record validation source inverse')
record_scope=dict(vars(parent));exec(compile(record_changed,__file__+':records','exec'),record_scope)
projection_records=record_scope['validate_records']


def validate_records(observer,rows,rank,useful):
    if observer['fine_observer_version']==3:return parent.validate_records(observer,rows,rank,useful)
    updates=projection_records(observer,rows,rank,useful)
    require(observer['decoder_projection_brackets']==35,'All original decoder projection brackets')
    summaries=observer['per_update_useful_conservation']
    require([s['update']for s in summaries]==list(range(1,updates+1)),'Every projection ledger retained')
    for summary in summaries:
        current=[r for r in observer['records']if r['update']==summary['update']]
        projected=[r for r in current if r['unit'].startswith('small_original_decoder_projection_VJP_')]
        residual=[r for r in current if r['unit']=='small_original_backward_residual']
        require(len(projected)==35 and sorted(r['projection_layer_index']for r in projected)==list(range(35))
          and all(r['projection_input_gradients']==2 and r['projection_hidden_and_per_layer_input_completed']for r in projected),
          'Each decoder projection has both actual input-gradient completions')
        require(len(residual)==1 and residual[0]['useful_flops']==summary['backward_residual_flops']
          and sum(r['useful_flops']for r in projected)==summary['decoder_projection_backward_flops']
          and summary['decoder_projection_layers']==35 and summary['records_expected']==142,
          'Exact disjoint projection and remaining global residual work')
    return updates


source=inspect.getsource(parent.build)
before=source[source.index('    entry_groups = '):source.index('    require(command[')]
after="    entry_groups = {'small_sft_util50_bank12_controller.py': 3, 'small_sft_util50_projection_controller.py': 1, 'small_sft_util50_projection_2ms_controller.py': 1, 'small_sft_util50_head_controller.py': 1}\n"
edits=[(before,after),
 ('def build(run, job, seed7_job, seed11_job, seed11_candidate):','def build(run, job, seed7_job, seed11_job, seed11_candidate, seed11_training_job):'),
 ("        observer = evidence.read(run / f'rank{rank}.observer.json');observers.append(observer)",
  "        observer = evidence.read(run / f'rank{rank}.observer.json');observers.append(observer)\n        require(observer['query_policy']['interval_seconds']==(.002 if Path(command[1]).name in ('small_sft_util50_projection_2ms_controller.py','small_sft_util50_head_controller.py')else .001),'Exact prospective query cadence; actual completion bounds retained')"),
 (source[source.index('    normalized = []\n'):source.index("    whole = bounds['whole']")],
  '    precision_bounds = all_bf16_efficiency(bounds)\n'),
 ("        clocks.append((observer['ingress']['start_ns'], observer['ingress']['utc_ns']))",
  "        validate_extra(evidence,run,rank,updates)\n        clocks.append((observer['ingress']['start_ns'], observer['ingress']['utc_ns']))"),
 ("    quality11 = quality(evidence, seed11_job, seed11_candidate, 'small-sft50-scheduled-seed11-candidate17-v1')",
  "    validate_second_seed(evidence,job.parent,seed11_candidate,seed11_training_job,manifest,native['per_rank'][0]['initial_adapter_sha256'])\n    quality11 = quality(evidence, seed11_job, seed11_candidate, seed11_training_job)"),
 ("HERE / 'small_sft_mixed_run.py'","HERE / 'small_sft_bf16_balanced_run.py'"),
 ('qualified_50pct_BF16_reference_sustained_mfu','qualified_50pct_precision_normalized_sustained_mfu'),
 ('BF16 stored weights/adapters and boundaries; frozen MLP FP16 accumulation with1024 gradient scaling; attention BF16/FP32; scheduled2048-query global attention; original BF16 reference peak1124.1TF/s',
  'BF16/F32 matrix products and native BF16 boundaries; exact CSR causal512 masks;12288-row frozen MLP exchange with persistent buffers; frozen PLE replay; independent-head batching pinned per producer; actual dense BF16/F32 peak1124.1TF/s')]
changed=source
for before,after in edits:
    require(changed.count(before)==1,'Unique balanced readout source seam');changed=changed.replace(before,after,1)
inverse=changed
for before,after in reversed(edits):inverse=inverse.replace(after,before,1)
require(inverse==source,'Exact readout source inverse')
scope=dict(vars(parent),__file__=__file__,numerical=numerical,validate_records=validate_records,validate_extra=validate_extra,all_bf16_efficiency=all_bf16_efficiency,validate_second_seed=validate_second_seed)
exec(compile(changed,__file__+':build','exec'),scope);build=scope['build']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','job','seed7-job','seed11-job','seed11-candidate','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--seed11-training-job',required=True)
    args=parser.parse_args();result=build(args.run,args.job,args.seed7_job,args.seed11_job,args.seed11_candidate,args.seed11_training_job)
    with args.output.open('x')as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:result[k]for k in ('qualified_50pct_precision_normalized_sustained_mfu','MFU_whole','lowest_minute_MFU_lower_pct')}))
