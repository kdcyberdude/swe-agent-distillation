"""Verify cold matched17 BF16 job costs against the exact external quality endpoints."""
import argparse
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('balanced_job_evidence',HERE/'small_sft_mixed_readout.py')
parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
require=parent.require


def case(evidence,job,label,quality_job):
    manifest,launch,_=evidence.job(job)
    command=manifest['command'];run=Path(command[command.index('--output')+1])
    require(manifest['gpus']==list(range(6)) and launch['uuids']==parent.base.UUIDS,
      'Exclusive six-board whole-job measurement')
    rows=evidence.read(run/'result.json')['cases']
    require(sum(row['label']==label for row in rows)==1,'Unique measured recipe')
    row=next(row for row in rows if row['label']==label);path=run/label
    require(row['exit_code']==0 and row['seconds']==(row['end_ns']-row['start_ns'])/1e9
      and row['command'][-2:]==['--repeats','17'],'Cold launch through successful process exit')
    energy=parent.base.archived(job,manifest,parent.base.RESEARCH/'sft_mfu_20261013/energy_windows.py')
    evidence.verify(run/'board-energy.jsonl')
    measured=energy.readout(run/'board-energy.jsonl',parent.base.UUIDS,row['start_ns'],end_ns=row['end_ns'])['windows'][0]
    require(json.loads(json.dumps(measured,allow_nan=False))==row['board_energy'],
      'Recomputed complete six-board energy envelope')
    native=evidence.read(path/'result.json')
    require(native['inputs_sha256']==parent.base.INPUT_SHA and native['world_size']==6
      and native['lora_rank']==32 and native['lora_alpha']==64 and native['precision']=='BF16'
      and native['useful_model_training_flops_estimate']==parent.WORK
      and native['measured_loop']['updates']==len(native['aggregate'])==17
      and native['trajectory'] and not native['diagnostic_timing'],'Original matched17 training work')
    from safetensors.torch import load_file
    reference=load_file(str(evidence.verify(path/'rank2.training-state.safetensors')))
    require(len(reference)==400 and {float(v.item())for k,v in reference.items()if 'step'in k}=={17.},
      'Complete native Adam update17 state')
    for rank in range(6):
        state=load_file(str(evidence.verify(path/f'rank{rank}.training-state.safetensors')))
        require(set(state)==set(reference)and all(v.isfinite().all()and v.equal(reference[k])for k,v in state.items()),
          'Finite identical adapter and Adam replicas')
        if label=='balanced':
            require(any(Path(arg).name=='small_sft_bf16_balanced_run.py'for arg in row['command']),
              'Measured public entrypoint')
            completed=evidence.read(path/f'rank{rank}.runner-complete.json')
            parent.validate_cache(completed,completed['mlp_replay'],17)
            peer=completed['mlp_replay']['peer']
            require(peer['rows']==12288 and peer['forwards']==peer['backwards']==630
              and peer['bytes']==0 and peer['input_bank_count']==(0 if rank in (2,3,4)else 35),
              'Persistent peer implementation completed every update')
            allocator=evidence.read(path/f'rank{rank}.allocator.json')['stats']
            require(allocator['num_alloc_retries']==allocator['num_ooms']==0,'Stable bounded allocator')
    row['quality_vs_original_native17']=parent.quality(evidence,quality_job,path/'rank2.training-state.safetensors',manifest['label'])
    report=evidence.read(quality_job/'worker/quality.json')
    score=report['scores'][report['paired_repository_uncertainty']['candidate_label']]['score']
    return row,native,manifest,report,score


def build(control_job,candidate_job,control_quality,candidate_quality):
    control_job,candidate_job,control_quality,candidate_quality=map(lambda p:Path(p).resolve(),
      (control_job,candidate_job,control_quality,candidate_quality))
    evidence=parent.Evidence();evidence.verify(Path(__file__))
    before,control,control_manifest,quality0,score0=case(evidence,control_job,'BF16',control_quality)
    after,candidate,candidate_manifest,quality1,score1=case(evidence,candidate_job,'balanced',candidate_quality)
    require(Path(control_manifest['command'][1]).name=='small_sft_util50_job_pair.py'
      and Path(candidate_manifest['command'][1]).name=='small_sft_util50_bank_job.py',
      'Declared cold-cache whole-job producers')
    identity=('model','model_config_sha256','checkpoint_header_sha256','checkpoint_bytes','huggingface_revision',
      'precision','torch','transformers','uuids','assignment','example_order','inputs_sha256')
    require(all(control[k]==candidate[k]for k in identity),'Matching model, runtime and document assignment')
    initials=[{r['initial_adapter_sha256']for r in report['per_rank']}for report in (control,candidate)]
    require(len(initials[0])==1 and initials[0]==initials[1],'Matching seed7 initialization')
    for name in ('small_sft_run.py','sft.py','training_state.py','../resum_training.py','../gpu_setup/flops.py'):
        path=str((HERE/name).resolve())
        require(path in control_manifest['source_sha256']and control_manifest['source_sha256'][path]==candidate_manifest['source_sha256'].get(path),
          'Unchanged control runtime: '+path)
    require(all(quality0[k]==quality1[k]for k in ('fixture_sha256','scorer_sha256','attention','torch')),
      'Same external examples and original HF-SDPA scorer')
    quality_manifest,_,_=evidence.job(candidate_quality)
    statistics=parent.base.archived(candidate_quality,quality_manifest,parent.base.RESEARCH/'analyze_sft_quality_pair_v1.py')
    paired=statistics.bootstrap(score0['per_repo'],score1['per_repo'])
    paired.update(observed_delta_NLL=score1['nll']-score0['nll'],margin_nats_per_token=.01)
    require(paired['upper95_nats_per_token']<=.01,'Exact current BF16 versus balanced matched17 noninferiority')
    return dict(qualified_matched17_pilot=True,cases=[before,after],paired_current_BF16_vs_balanced=paired,
      whole_job_speedup=before['seconds']/after['seconds'],
      board_energy_reduction_lower_fraction=1-after['board_energy']['joules_upper']/before['board_energy']['joules_lower'],
      board_energy_reduction_upper_fraction=1-after['board_energy']['joules_lower']/before['board_energy']['joules_upper'],
      evidence_sha256=evidence.hashes,
      scope='Cold launch through process exit at exact matched17 external NLL endpoints, including setup, compilation, warmup, reset, waits, exports and teardown. Reuses the unchanged recent BF16 control. Single timing observation per recipe; excludes scoring costs, CPU/RAM/PSU, convergence and SWE repair quality.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('control-job','candidate-job','control-quality','candidate-quality','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();result=build(a.control_job,a.candidate_job,a.control_quality,a.candidate_quality)
    with a.output.open('x')as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:result[k]for k in ('qualified_matched17_pilot','whole_job_speedup','board_energy_reduction_lower_fraction')}))
