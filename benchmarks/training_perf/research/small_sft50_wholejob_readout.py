"""Close cold-start matched17 job costs and exact common-HF-SDPA quality endpoints."""
import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('mixed_evidence', HERE.parent / 'small_sft_mixed_readout.py')
mixed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mixed)
require = mixed.require


def build(run, job, native_quality, mixed_quality):
    run, job, native_quality, mixed_quality = [Path(p).resolve() for p in (run, job, native_quality, mixed_quality)]
    evidence = mixed.Evidence()
    evidence.verify(Path(__file__))
    evidence.verify(HERE.parent / 'small_sft_mixed_readout.py')
    manifest, launch, _ = evidence.job(job)
    require(manifest['gpus'] == list(range(6)) and launch['uuids'] == mixed.base.UUIDS
            and Path(manifest['command'][1]).name == 'small_sft50_job_pair.py'
            and manifest['command'][-1] == str(run), 'Exact exclusive six-GPU cold pair')
    result = evidence.read(run / 'result.json')
    cases = result['cases']
    require([c['label'] for c in cases] == ['BF16', 'mixed']
            and cases[0]['end_ns'] < cases[1]['start_ns'], 'Independent sequential cold-cache cases')
    energy = mixed.base.archived(job, manifest, mixed.base.RESEARCH / 'sft_mfu_20261013/energy_windows.py')
    evidence.verify(run / 'board-energy.jsonl')
    from safetensors.torch import load_file
    endpoints = []
    trajectories = []
    for case in cases:
        path = run / case['label']
        require(case['exit_code'] == 0 and case['seconds'] == (case['end_ns']-case['start_ns'])/1e9
                and case['command'][-2:] == ['--repeats', '17'], 'Complete launch-to-exit matched17')
        measured = energy.readout(run / 'board-energy.jsonl', mixed.base.UUIDS,
                                  case['start_ns'], end_ns=case['end_ns'])['windows'][0]
        require(json.loads(json.dumps(measured, allow_nan=False)) == case['board_energy'],
                'Recomputed whole-job board-energy envelopes')
        native = evidence.read(path / 'result.json')
        trajectories.append(native)
        require(native['inputs_sha256'] == mixed.base.INPUT_SHA and native['world_size'] == 6
                and native['lora_rank'] == 32 and native['lora_alpha'] == 64
                and native['useful_model_training_flops_estimate'] == mixed.WORK
                and native['measured_loop']['updates'] == len(native['aggregate']) == 17
                and native['trajectory'] and not native['diagnostic_timing'], 'Same original model work and adapters')
        initial = {rank['initial_adapter_sha256'] for rank in native['per_rank']}
        require(len(initial) == 1, 'Common initialization within each cohort')
        endpoints.append(initial.pop())
        reference = load_file(str(evidence.verify(path / 'rank2.training-state.safetensors')))
        require({float(v.item()) for k, v in reference.items() if 'step' in k} == {17.}, 'Native Adam step17')
        for rank in range(6):
            state = load_file(str(evidence.verify(path / f'rank{rank}.training-state.safetensors')))
            require(set(state) == set(reference) and all(v.isfinite().all() and v.equal(reference[k])
                    for k, v in state.items()), 'Finite identical adapter/Adam replicas')
            runner = evidence.read(path / f'rank{rank}.runner.json')
            if case['label'] == 'mixed':
                require(all(manifest['source_sha256'].get(name) == digest
                            for name, digest in runner['actual_implementation_sha256'].items()),
                        'Actual public mixed provider matches archived source pins')
        case['quality_vs_original_native17'] = mixed.quality(evidence,
            native_quality if case['label'] == 'BF16' else mixed_quality,
            path / 'rank2.training-state.safetensors', manifest['label'])
    require(len(set(endpoints)) == 1, 'Matched seed7 initialization across recipes')
    identity = ('model', 'model_config_sha256', 'checkpoint_header_sha256', 'checkpoint_bytes',
                'huggingface_revision', 'precision', 'torch', 'transformers', 'uuids',
                'assignment', 'example_order', 'inputs_sha256')
    require(all(trajectories[0][key] == trajectories[1][key] for key in identity),
            'Matched checkpoint, runtime and document assignment')
    scores = []
    for quality_job in (native_quality, mixed_quality):
        report = evidence.read(quality_job / 'worker/quality.json')
        scores.append(report['scores'][report['paired_repository_uncertainty']['candidate_label']]['score'])
    quality_manifest, _, _ = evidence.job(mixed_quality)
    statistics = mixed.base.archived(mixed_quality, quality_manifest, mixed.base.RESEARCH / 'analyze_sft_quality_pair_v1.py')
    paired = statistics.bootstrap(scores[0]['per_repo'], scores[1]['per_repo'])
    paired.update(observed_delta_NLL=scores[1]['nll']-scores[0]['nll'], margin_nats_per_token=.01,
                  pilot_noninferiority_pass=paired['upper95_nats_per_token'] <= .01)
    require(paired['pilot_noninferiority_pass'], 'Exact mixed versus currentBF16 noninferiority')
    baseline, candidate = cases
    return dict(qualified_matched17_pilot=True, cases=cases, paired_current_BF16_vs_mixed=paired,
                whole_job_speedup=baseline['seconds']/candidate['seconds'],
                board_energy_reduction_lower_fraction=1-candidate['board_energy']['joules_upper']/baseline['board_energy']['joules_lower'],
                board_energy_reduction_upper_fraction=1-candidate['board_energy']['joules_lower']/baseline['board_energy']['joules_upper'],
                evidence_sha256=evidence.hashes,
                scope='Single cold-cache launch-to-exit pair at matched17 endpoints passing the prospective .01-nats/token heldout NLL gate. Includes setup/compilation/warmup/export/teardown and all six board waits. Excludes scoring time/energy, CPU/RAM/PSU, convergence and SWE repair quality; no statistical claim about timing repeatability.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'job', 'native-quality', 'mixed-quality', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    result = build(a.run, a.job, a.native_quality, a.mixed_quality)
    with a.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False);f.write('\n')
    print(json.dumps({k: result[k] for k in ('qualified_matched17_pilot', 'whole_job_speedup', 'board_energy_reduction_lower_fraction')}))
