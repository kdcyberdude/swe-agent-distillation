"""Reuse closed exact pair numerics, then fresh public8 and bounded native12."""
import argparse
import json
from pathlib import Path

import inference_adk_31b_mtp4_lanes12 as base
import inference_adk_31b_mtp4_decode_pairs as pairs
from inference_adk_request_screen import sha
from inference_adk_power_tail import wait_for_board_tail


def retained_numerics(spec):
    path = Path(spec['retained_pair_numerics'])
    assert sha(path) == spec['retained_pair_numerics_sha256']
    proof = json.loads(path.read_text())
    assert all(proof[k] for k in ('retained_numerical_evidence_qualified','public8_correct_and_repeat',
        'same_engine18_token_text_finish_top5_5e4_passed','cross6_token_text_finish_top5_5e4_passed'))
    assert proof['geometry']['actual_two_by_five_batches'] > 0
    assert sha(Path(__file__).with_name('inference_31b_mtp4_decode_pairs.py')) == proof['scheduler_source_sha256']
    for source,digest in proof['source_sha256'].items(): assert sha(Path(source)) == digest
    return dict(path=str(path),sha256=sha(path),source_run=proof['run'],
        paired_batches=proof['geometry']['actual_two_by_five_batches'],numerical_evidence_qualified=True,
        scope='Retained26/cross6 numerical and actualM10 evidence, not fresh responses/timing or a successful original run closure.')


def screen(selected,config,directory,worker,*,clock,spec):
    retained = retained_numerics(spec)
    began = clock()
    canary = base.mtp.NATIVE_SCREEN(selected,config,directory,worker,clock=clock,spec=spec)
    folder = directory/'mtp_bootstrap'; folder.mkdir(exist_ok=True)
    (folder/'summary.json').write_text(json.dumps(canary,indent=2)+'\n')
    if not canary['initialization_and_native_MTP_proof_passed']:
        raise ValueError('Fresh original public8/MTP runtime gate failed; no actors admitted')
    (directory/'retained_pair_numerics.json').write_text(json.dumps(retained,indent=2)+'\n')
    base.choices(directory,'before_actors')
    folder = directory/'native_mtp4_lanes12'; folder.mkdir()
    def witness(edge):
        placement = base.history.post(config['port'],'collective_rpc',dict(method='gemma31b_partition_witness',timeout=30))
        base.history.policy.verify_policy(placement['results'])
        base.history.partition.verify_placement(placement['results'],spec['pp_layer_partition'])
        (folder/(edge+'_placement.json')).write_text(json.dumps(placement,indent=2)+'\n')
        memory = base.history.post(config['port'],'collective_rpc',dict(method='gemma31b_KV_witness',timeout=30))
        assert len(memory['results']) == 6 and all(r['max_requests'] == 12 and r['capacity'] == 2048
            and r['max_in_flight_tokens'] == 14336 and not r['hybrid_disabled'] for r in memory['results'])
        (folder/(edge+'_KV.json')).write_text(json.dumps(memory,indent=2)+'\n')
        runtime = base.history.post(config['port'],'collective_rpc',dict(method='gemma31b_mtp_witness',timeout=30,
            kwargs=dict(reset=edge == 'before')))
        base.mtp.validate_runtime(runtime['results'],after=edge == 'after')
        (folder/(edge+'_runtime.json')).write_text(json.dumps(runtime,indent=2)+'\n')
        with base.history.urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:
            raw = response.read().decode()
        metrics = base.history.parse_metrics(raw)
        preemptions = [v for k,v in metrics.items() if k.startswith('vllm:num_preemptions_total{')]
        assert preemptions and all(v == 0 for v in preemptions)
        (folder/(edge+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=metrics),indent=2)+'\n')
    mode = directory/'request_pipeline_mode.tmp'
    mode.write_text(json.dumps(dict(phase='MTP4_native_ADK12',isolated=True,token_budget=1024)))
    mode.replace(directory/'request_pipeline_mode.json')
    witness('before')
    result = base.campaign(selected,config,directory,worker,clock=clock)
    witness('after'); base.choices(directory,'after_actors')
    end = clock(); wait_for_board_tail(directory/'performance/boards.csv',end,spec['serving_gpu_uuids'])
    result.update(initialization_and_native_MTP_proof_passed=True,fresh_public_gate=canary,
        retained_pair_numerics=retained,native_MTP4_runtime_verified=True,
        measured_minutes=(end-began)/60,native_measured_seconds=result['measured_end_monotonic']-result['measured_start_monotonic'],
        scope=result['scope']+' Original26/cross6 exact numerical evidence reused from a separate closed run. '
            'That original run remains failed at its obsolete singleton observer guard; no old responses '
            'or timings are copied into this run. Fresh originalpublic8/cacheA/placement/KV/runtime gates '
            'precede current native12/120s. Short six-request replay underfills paired PP groups; '
            'native12 measures whether real actor readiness fills them. No full quality, matched '
            'whole-job gain, useful32K or600s qualification.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def run(args,spec):
    retained_numerics(spec)
    before = base.configure,base.screen
    base.configure,base.screen = pairs.configure,screen
    try: return base.run(args,spec)
    finally: base.configure,base.screen = before


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True); args = parser.parse_args()
    run(args,json.loads(args.spec.read_text()))
