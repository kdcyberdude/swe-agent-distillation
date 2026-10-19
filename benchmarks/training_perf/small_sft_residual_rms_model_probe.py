"""Bounded native/fused/native seven-update bracket; state hashes, no weights."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys


USEFUL = 2590246697959424
TOKENS = (32140,32101,32212,32142,32078,32157)
UPDATES = 7
FLOOR_SECONDS = .037289


def read(path):return json.loads(path.read_text())


def inspect_model(folder,*,fused):
    result=read(folder/'result.json')
    assert result['useful_model_training_flops_estimate']==USEFUL
    assert result['world_size']==6 and result['lora_rank']==32 and result['campaign_mutations']==0
    assert result['measured_loop']['updates']==UPDATES and not result['diagnostic_timing']
    assert len(result['aggregate'])==UPDATES
    states=[read(folder/f'rank{rank}.training-state.json') for rank in range(6)]
    assert all(len(s['tensors'])==400 and s['tensors']==states[0]['tensors'] for s in states)
    assert all(s['parameter_names']==states[0]['parameter_names'] for s in states)
    rank_rows=[]
    n=UPDATES+1
    for rank in range(6):
        source=rank in (2,3,4)
        rows=read(folder/f'rank{rank}.json')['rows']
        assert len(rows)==n and rows[0]['warmup']
        assert [row['optimizer_step'] for row in rows[1:]]==list(range(1,UPDATES+1))
        assert all(row['input_tokens']==TOKENS[rank] and math.isfinite(row['adapter_grad_norm']) for row in rows)
        run=read(folder/f'rank{rank}.runner-complete.json')
        cache,mlp=run['attention_cache'],run['mlp_replay']
        assert run['attention_calls']=={'local':56*n,'global':14*n}
        assert cache['cached_output_bytes']==mlp['bytes']==0
        assert cache['cached_forward_calls']==cache['reused_forward_calls']==7*n
        assert mlp['saved']==mlp['reused']==35*n
        peer=mlp['peer']
        assert peer['bytes']==0 and peer['forwards']==peer['backwards']==35*n
        assert peer['rows']==12288
        allocator=read(folder/f'rank{rank}.allocator.json')['stats']
        assert allocator['num_ooms']==allocator['num_alloc_retries']==0
        compressed=read(folder/f'rank{rank}.compressed-attention.json')
        assert compressed['passed'] and compressed['combined_reserved_peak_upper_bytes']<=(23 if source else 30)*2**30
        hashes=read(folder/f'rank{rank}.residual-rms-capture.json')
        assert hashes['restored'] and 'complete' not in hashes
        assert len(hashes['state_binary_exports_skipped'])==1
        assert not (folder/f'rank{rank}.training-state.safetensors').exists()
        operation=read(folder/f'rank{rank}.residual-rms.json')
        assert operation['restored'] and operation['enabled']==(fused and source)
        if fused and source:
            assert operation['root_pre_attention_fused'] is False
            assert set(operation['pre'])=={'attention','MLP'} and set(operation['post'])=={'attention','MLP','PLE'}
            assert all(value>0 for counts in (operation['pre'],operation['post']) for value in counts.values())
        rank_rows.append(dict(rank=rank,gradient_norms=[row['adapter_grad_norm'] for row in rows[1:]],
            masked_losses=[row['global_loss_contribution'] for row in rows[1:]],allocator=allocator,
            combined_reserved_peak_upper_bytes=compressed['combined_reserved_peak_upper_bytes'],fusion=operation))
    seconds=result['measured_loop']['mean_update_seconds']
    return dict(mean_update_seconds=seconds,loop_seconds=result['measured_loop']['seconds'],
        useful_MFU_percent=100*USEFUL/(seconds*1124.1e12),ranks=rank_rows,
        state_hashes={k:v['sha256'] for k,v in states[0]['tensors'].items()},
        matched={key:result[key] for key in ('inputs_sha256','checkpoint_header_sha256','model_config_sha256',
            'example_order','lora_rank','lora_alpha','precision')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--compressible-extension',type=Path,required=True)
    args=parser.parse_args();output=args.output;output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[2]
    cohorts=[]
    for name,fused in (('before',False),('candidate',True),('after',False)):
        if name=='after' and cohorts[0]['mean_update_seconds']-cohorts[1]['mean_update_seconds']<FLOOR_SECONDS:
            break
        folder=output/name
        command=[str(root/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',
            str(Path(__file__).with_name('small_sft_residual_rms_model_run.py')),'--output',str(folder),
            '--candidate','optimized','--attention-cache','--resident-cache','--repeats',str(UPDATES),
            '--compressible-extension',str(args.compressible_extension)]
        if fused:command.append('--residual-rms')
        with (output/(name+'.stdout')).open('x') as stdout,(output/(name+'.stderr')).open('x') as stderr:
            process=subprocess.run(command,stdout=stdout,stderr=stderr,timeout=210,cwd=root,
                env=dict(os.environ,PYTHONPATH=str(Path(__file__).parent)+os.pathsep+str(root)))
        assert process.returncode==0,(name,process.returncode)
        cohort=inspect_model(folder,fused=fused);cohort['name']=name;cohorts.append(cohort)
        (output/(name+'.summary.json')).write_text(json.dumps(cohort,indent=2)+'\n')
    assert all(row['matched']==cohorts[0]['matched'] for row in cohorts)
    comparisons=[]
    for row in cohorts[1:]:
        delta=max(abs(a-b)/max(abs(a),1e-30) for x,y in zip(cohorts[0]['ranks'],row['ranks'])
            for a,b in zip(x['gradient_norms'],y['gradient_norms']))
        comparisons.append(dict(cohort=row['name'],max_gradient_norm_relative_delta=delta,
            original_five_percent_trajectory_screen=delta<=.05,
            exact_state_tensors=sum(value==row['state_hashes'][key] for key,value in cohorts[0]['state_hashes'].items())))
    savings=min(row['mean_update_seconds'] for row in cohorts if row['name']!='candidate')-cohorts[1]['mean_update_seconds']
    eligible=len(cohorts)==3 and savings>=FLOOR_SECONDS and all(c['original_five_percent_trajectory_screen'] for c in comparisons)
    assert sum(path.stat().st_size for path in output.rglob('*') if path.is_file())<=2**30
    (output/'result.json').write_text(json.dumps(dict(passed=True,eligible=eligible,cohorts=cohorts,
        conservative_saving_seconds=savings,comparisons=comparisons,
        scope='Fresh seven-update complete-model bracket, including communication/checks. No sustained600 or new held-out training-quality proof; state identity and trajectory screen are separate evidence.'),indent=2)+'\n')
