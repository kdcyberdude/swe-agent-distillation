"""Close a fresh GPU2 embedding-row word/release proof without a model claim."""
import argparse,json
from pathlib import Path
try:
    from . import large_sft_run as base
    from . import large_sft_frozen_embedding_rows as rows
except ImportError:
    import large_sft_run as base
    import large_sft_frozen_embedding_rows as rows


def validate_report(plan,result,fixture):
    assert plan['physical_gpu']==2 and plan['GPU_GiB']==plan['host_GiB']==8 and plan['worker_seconds']==120
    assert result['passed'] and result['physical_gpu']==2 and result['source_sha256']==plan['source_sha256']
    assert not result['MFU_qualified'] and not result['training_quality_qualified'] and not result['actual_model_memory_qualified']
    assert result['actual_SFT_FLOPs_credited']==0
    assert [len(row['input_ids']) for row in fixture['examples']]==[32140,32101,32212,32142,32078,32157]
    selected=rows.tokens(fixture['examples']);assert len(selected)==4531 and fixture['global_target_tokens']==2027
    row=result['frozen_rows'];assert row['original_vocab']==262144 and row['hidden']==5376 and row['selected_rows']==len(selected)
    assert row['selected_scaled_embedding_words_exact']==4531*5376 and row['original_parameter_object_released']
    original=262144*5376*2;retained=4531*5376*2+262144*8
    assert row['original_weight_bytes']==original and row['retained_weight_and_map_bytes']==retained
    assert row['freed_logical_bytes']==row['measured_requested_byte_decrease_after_CUDA_join']==original-retained>0
    assert row['unknown_ID_maps_to_native_invalid_index'] and row['full_head_retained_on_last_stage_required']
    assert not row['training_objective_or_arithmetic_changed'] and not row['actual_model_memory_qualified'] and not row['MFU_qualified']
    assert result['checkpoint']['stat']==plan['checkpoint_identity']['stat'] and result['checkpoint']['header_sha256']==plan['checkpoint_identity']['header_sha256']
    assert 0<result['peak_GPU_reserved_bytes']<=8*2**30 and 0<result['peak_host_RSS_bytes']<=8*2**30 and 0<result['seconds']<=120
    assert result['native_embedding_class']
    return row


def closed(directory):
    directory=Path(directory);job,launch,receipt=(base.read(directory/name) for name in ('job.json','launch.json','receipt.json'))
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6)) and launch['job_sha256']==base.sha(directory/'job.json')
    assert launch['source_sha256']==job['source_sha256']
    for path,digest in job['source_sha256'].items():assert base.sha(directory/'sources'/digest)==digest,path
    path=job['command'][job['command'].index('--plan')+1];plan=base.read(directory/'sources'/job['source_sha256'][path])
    fixture=base.read(directory/'sources'/plan['source_sha256'][plan['inputs']]);result=base.read(directory/'worker/result.json');row=validate_report(plan,result,fixture)
    return dict(schema='large_sft_fresh_embedding_rows_readout_v1',passed=True,all4531_native_scaled_rows_and_release_passed=True,
        frozen_rows=row,native_embedding_class=result['native_embedding_class'],checkpoint=result['checkpoint'],
        peak_GPU_reserved_bytes=result['peak_GPU_reserved_bytes'],peak_host_RSS_bytes=result['peak_host_RSS_bytes'],whole_queue_job_seconds=receipt['wall_seconds'],
        job=dict(path=str(directory/'job.json'),sha256=base.sha(directory/'job.json')),result=dict(path=str(directory/'worker/result.json'),sha256=base.sha(directory/'worker/result.json')),
        source_sha256=plan['source_sha256'],actual_SFT_FLOPs_credited=0,actual_model_memory_qualified=False,
        full_GPU5_head_and_model_integration_qualification_required=True,MFU_qualified=False,training_quality_qualified=False,scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
