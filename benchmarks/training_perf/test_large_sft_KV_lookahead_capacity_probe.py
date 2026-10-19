import copy
import json

import pytest

from benchmarks.training_perf import large_sft_KV_lookahead_capacity_probe as probe


def test_capacity_plan_requires_closed_byte_proofs_and_matching_sources(tmp_path,monkeypatch):
    source=tmp_path/'source.py';source.write_text('native source\n')
    evidence=tmp_path/'admission.json'
    admission=dict(admitted=True,all6_ring_decoder_stage_jobs_closed=True,
        source_sha256={str(source):probe.base.sha(source)})
    evidence.write_text(json.dumps(admission))
    checkpoint=probe.base.ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    plan=dict(physical_gpu=2,capacity_only=True,worker_seconds=390,CUDA_guard_bytes=2**30,
        inputs=str(source),source_sha256=admission['source_sha256'].copy(),
        checkpoint_identity=dict(path=str(checkpoint)),
        capacity_operation_admission=dict(path=str(evidence),sha256=probe.base.sha(evidence)))
    checked=[]
    monkeypatch.setattr(probe.original,'verify_checkpoint',lambda identity:checked.append(identity) or 'verified')
    assert probe.validate_plan(plan)=='verified' and len(checked)==1
    with pytest.raises(AssertionError,match='Close all6 native operation proofs'):
        probe.validate_plan({**plan,'capacity_operation_admission':None})
    for change in [dict(physical_gpu=6),dict(CUDA_guard_bytes=0),dict(worker_seconds=900)]:
        with pytest.raises(AssertionError):probe.validate_plan({**plan,**change})
    admission['all6_ring_decoder_stage_jobs_closed']=False;evidence.write_text(json.dumps(admission))
    plan['capacity_operation_admission']['sha256']=probe.base.sha(evidence)
    with pytest.raises(AssertionError):probe.validate_plan(plan)
    admission['all6_ring_decoder_stage_jobs_closed']=True;evidence.write_text(json.dumps(admission))
    plan['capacity_operation_admission']['sha256']=probe.base.sha(evidence)
    source.write_text('changed native source\n')
    with pytest.raises(AssertionError):probe.validate_plan(plan)
    assert len(checked)==1


def execution(card,debug):
    indices,cached=probe.CASES[card];layers=[]
    for index in indices:
        gpu=index in cached
        row=dict(index=index,attention_calls=32,replay_calls=32,skipped_attention_replays=32,
            native_projection_checks=dict.fromkeys(('O','gate','up','down'),0),
            projection_reuses=dict.fromkeys(('O','gate','up','down'),32),
            value_cache=dict(closed=True,raw_BF16=True,copy_events=64,total_tokens=32212,capacity_tokens=32212,
                puts=32,prefetches=32,takes=32,host_capacity_bytes=32212*(10752 if gpu else 59136)*2,
                host_useful_bytes=32212*(10752 if gpu else 59136)*2,GPU_MLP_capacity_bytes=32212*48384*2 if gpu else 0))
        if index%6==5:
            row['global_statistics']=[dict(stored=0,consumed=0),dict(stored=316,consumed=316,
                warm_duplicates=0,remaining_entries=0,remaining_bytes=0)]
        else:
            row['native_QKV_lookahead']=dict(prepares=31,discarded_O_stubs=31,base_captures=93,base_hits=93,
                base_debug_native_checks=93 if debug else 0,fresh_base_outputs=3,extra_root_events_joined=True,
                KV_ring_bytes=2*16*2048*256*2)
        layers.append(row)
    return dict(layers=layers)


@pytest.mark.parametrize('card',[2,5])
def test_full_stage_reports_require_every_layer_cache_and_native_lookahead_lifetime(card):
    report=execution(card,True);probe.validate_execution(report,card,True)
    production=execution(card,False);probe.validate_execution(production,card,False)
    with pytest.raises(AssertionError):probe.validate_execution(production,card,True)
    damaged=copy.deepcopy(report);damaged['layers'].pop()
    with pytest.raises(AssertionError):probe.validate_execution(damaged,card,True)
    damaged=copy.deepcopy(report);damaged['layers'][0]['native_QKV_lookahead']['extra_root_events_joined']=False
    with pytest.raises(AssertionError):probe.validate_execution(damaged,card,True)
    damaged=copy.deepcopy(report);damaged['layers'][0]['value_cache']['GPU_MLP_capacity_bytes']=1
    with pytest.raises(AssertionError):probe.validate_execution(damaged,card,True)
    damaged=copy.deepcopy(report);damaged['layers'][-1 if card==5 else 5]['global_statistics'][1]['remaining_entries']=1
    with pytest.raises(AssertionError):probe.validate_execution(damaged,card,True)
