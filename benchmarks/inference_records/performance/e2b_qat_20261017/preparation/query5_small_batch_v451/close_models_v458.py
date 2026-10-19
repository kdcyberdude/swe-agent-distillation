"""Independent CPU closure of the native/split2 near32K model pair."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))

from inference_adk_flops import coefficients
from inference_adk_qat_attention_probe import sha
from inference_adk_qat_mtp_compatibility import validate_runtime
from inference_adk_qat_mtp_phase_readout import readout
from inference_adk_qat_mtp_positions_witness import active_view
from inference_adk_qat_spec_witness import reconcile


def close(output, variant, version):
    output.mkdir(parents=True, exist_ok=False)
    job = ROOT / f'benchmarks/results/training_perf/gpu_queue/jobs/e2b-QAT-q5-small-model-{variant}-v{version}'
    receipt = json.loads((job / 'receipt.json').read_text())
    manifest = json.loads((job / 'job.json').read_text())
    spec = json.loads(Path(manifest['command'][3]).read_text())
    work = Path(spec['work']) / 'results'
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    for path, digest in manifest['source_sha256'].items():
        assert sha(path) == digest and sha(job / 'sources' / digest) == digest
    result = json.loads((work / 'results.json').read_text())
    assert result['passed'] and result['native_observed_native_all_tokens_equal']
    validate_runtime(result['runtime'], draft_tokens=4)
    assert result['configuration']['max_num_seqs'] == 24
    source_input = json.loads((Path(spec['capture']) / 'input.json').read_text())
    data = json.loads((work / 'input.json').read_text())
    assert data['prompt_token_ids'] == source_input['prompt_token_ids'] and len(data['prompt_token_ids']) == 31485
    assert len(set(data['cache_salts'])) == data['count'] == 24
    capacity = json.loads((work / 'capacity.json').read_text())
    assert capacity['requested_batch'] == 24 and capacity['max_concurrency_32768'] >= 27.6
    phases = json.loads((work / 'phases.json').read_text())
    warm = json.loads((work / 'warmup.json').read_text())['responses']
    assert len(warm) == 24 and all(row['cached_tokens'] == 0 and len(row['output_token_ids']) == 1 for row in warm)
    assert [p['name'] for p in phases] == ['native_prime', 'native_before', 'observed', 'native_after']
    assert all(len(p['responses']) == 24 for p in phases)
    controls = phases[1:]
    comparisons = []
    for left, right in ((0, 2), (0, 1), (1, 2)):
        differing = []
        for a, b in zip(controls[left]['responses'], controls[right]['responses'], strict=True):
            positions = [i for i, (x, y) in enumerate(zip(a['output_token_ids'], b['output_token_ids'], strict=True)) if x != y]
            if positions:
                differing.append(dict(request_index=a['index'], first_difference=positions[0], different_tokens=len(positions)))
        comparisons.append(dict(left=controls[left]['name'], right=controls[right]['name'],
            matched_requests=24-len(differing), differing_requests=differing))
    assert all(c['matched_requests'] == 24 for c in comparisons)
    assert all(r['original_prompt_matches'] and r['prompt_tokens'] == 31485
        and r['cached_tokens'] >= 31485 - 512 and r['finish_reason'] == 'length'
        and len(r['output_token_ids']) == 128 for phase in phases for r in phase['responses'])
    assert len({r['request_id'] for r in warm + [r for p in phases for r in p['responses']]}) == 120
    profile = json.loads((work / 'profile.json').read_text())
    assert profile['restored'] and sha(work / 'profile.json') == result['profile_sha256']
    begin = json.loads((work / 'profile_begin.json').read_text())
    assert begin['installed'] and begin['fused_selected'] and begin['draft_steps'] == 4
    # Recompute every physical page set from saved integer tables. Do not rely
    # on the worker's Boolean proof or mistake evicted/null local slots for sharing.
    from safetensors.torch import load_file
    physical = profile['physical_pages']
    readable_pages = work / 'physical_pages.safetensors'
    assert sha(readable_pages) == physical['tensors_sha256']
    tables = load_file(readable_pages, device='cpu')
    groups = []
    for g in physical['groups']:
        tensor = tables[f"group{g['group']}"]
        assert tensor.shape[0] == len(g['counts']) == 24
        pages = [{int(v) for v in row[:count].tolist() if int(v)}
                 for row, count in zip(tensor, g['counts'], strict=True)]
        overlaps = sum(len(pages[i] & pages[j]) for i in range(24) for j in range(i))
        minimum = min(map(len, pages))
        assert minimum == g['minimum_nonzero_pages'] and overlaps == g['overlaps']
        groups.append(dict(group=g['group'], minimum_nonzero_pages=minimum,
            overlaps=overlaps, kernel_block_size=g['kernel_block_size'],
            minimum_covered_tokens=minimum*g['kernel_block_size']))
    assert physical['full_prefix_disjoint'] and any(g['overlaps'] == 0
        and g['minimum_covered_tokens'] >= 31485 - 512 for g in groups)
    probe = next(r for r in profile['frames'] if r['index'] == physical['frame_index'])
    assert probe['physical_page_probe_excluded'] and probe['num_reqs'] == 24 and not probe['has_prefill']
    assert min(probe['computed_tokens']) >= 31485
    timing = readout(profile, 24)
    assert timing['excluded_probe_frames'] == [physical['frame_index']]
    full = [r for r in profile['frames'] if not r['has_prefill'] and r['num_reqs'] == 24
            and not r.get('physical_page_probe_excluded')]
    assert full and min(min(r['computed_tokens']) for r in full) >= 31485
    # Reuse the independently established committed-position verifier on all
    # cold and hot replies. This does not give cached diagnostic work MFU credit.
    responses = warm + [r for p in phases for r in p['responses']]
    responses = [dict(r, generated_tokens=len(r['output_token_ids'])) for r in responses]
    code = ROOT / 'benchmarks/training_perf'
    retained = active_view(work / 'step_work', output / 'active_step_work',
        sha(code / 'inference_adk_qat_mtp_scheduler.py'),
        sha(code / 'inference_adk_qat_spec_scheduler.py'), draft_tokens=4)
    config = json.loads((Path(spec['model']) / 'config.json').read_text())
    accounting = reconcile(output / 'active_step_work', responses, coefficients(config))
    assert accounting['completed_requests'] == 120
    report = dict(passed=True, GPU_receipt=receipt, source_pins_verified=len(manifest['source_sha256']),
        batch=24, prompt_tokens=31485, phase_tokens=3072, total_hot_tokens=12288, control_tokens=9216,
        all_native_observed_native_tokens_equal=True, output_comparisons=comparisons,
        native_repeat_gate_passed=True, observer_qualified=True, capacity=capacity,
        physical_groups=groups, native_fused_runtime=begin, timing=timing,
        phase_wall_seconds={p['name']:p['wall_seconds'] for p in phases},
        full_batch_computed_token_range=[min(min(r['computed_tokens']) for r in full),
            max(max(r['computed_tokens']) for r in full)],
        reconciliation=accounting, retained_ledger=retained,
        original_metrics=result['native_spec_metrics'],
        scope='One static-policy5090 diagnostic after a declared saved same-sampling primer. '
              'Within-engine pre-profile/profile/post-profile output arrays match. '
              'Across-engine equality is checked separately. '
              'All warm/hot outputs, actual private page identities, source '
              'snapshots and committed positions independently checked. Timings are disjoint '
              'main-stream spans including host submission gaps. No throughput speedup, '
              'useful MFU, power/bandwidth, task-quality or sustained qualification.')
    uniform = [r for r in full if r['scheduled_tokens'] == 120 and r['scheduled_per_request'] == [5] * 24]
    assert uniform
    report['uniform_q5'] = readout(dict(frames=uniform), 24)
    assert all(r['target_full_graph'] and r['draft_path'] == 'fused' and r['draft_graph_mode'] == 'FULL'
               for r in full)
    report['attention_policy'] = result['attention_policy']
    if variant == 'split2':
        policy = result['attention_policy']['small_batch_split2']
        assert policy['installed'] and policy['installed_before_model_capture']
        assert policy['selected_python_calls'] > 0 and policy['contexts'] == [24]
        assert policy['helper_sha256'] == manifest['source_sha256'][str(code / 'inference_adk_qat_query5_segments.py')]
    else:
        assert 'small_batch_split2' not in result['attention_policy']
        assert result['attention_policy']['selected_calls'] == 0
    (output / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(passed=True, source_pins=report['source_pins_verified'],
        phase_percent=timing['groups']['decode_full_batch']['phase_percent'],
        graph_modes=timing['graph_modes'], completed_requests=accounting['completed_requests'])))




def main(output):
    import statistics
    output.mkdir(parents=True, exist_ok=False)
    reports = {}
    generated = {}
    for variant, version in (('native', 456), ('split2', 457)):
        close(output / variant, variant, version)
        reports[variant] = json.loads((output / variant / 'audit.json').read_text())
        spec = json.loads((Path(__file__).parent / f'{variant}_spec_v{version}.json').read_text())
        work = Path(spec['work']) / 'results'
        generated[variant] = json.loads((work / 'results.json').read_text())
    native, candidate = generated['native'], generated['split2']
    assert native['configuration'] == candidate['configuration']
    assert native['input_sha256'] == candidate['input_sha256']
    fields = ('index', 'prompt_tokens', 'cached_tokens', 'finish_reason', 'original_prompt_matches', 'output_token_ids')
    cases = []
    for left, right in zip(native['phases'][1:], candidate['phases'][1:], strict=True):
        assert left['name'] == right['name']
        for a, b in zip(left['responses'], right['responses'], strict=True):
            equal = {key: a[key] == b[key] for key in fields}
            different = [i for i, (x, y) in enumerate(zip(a['output_token_ids'], b['output_token_ids'], strict=True)) if x != y]
            cases.append(dict(phase=left['name'], index=a['index'], equal=equal,
                first_different_token=different[0] if different else None, passed=all(equal.values())))
    assert len(cases) == 72
    for field in ('queries', 'generated_tokens', 'computed_prompt_tokens', 'useful_matrix_flops'):
        assert reports['native']['reconciliation'][field] == reports['split2']['reconciliation'][field]
    walls = {v: [p['wall_seconds'] for p in r['phases'][1:]] for v, r in generated.items()}
    phase = {v: r['uniform_q5']['groups']['decode_full_batch'] for v, r in reports.items()}
    means = {v: {k: val / r['frames'] for k, val in r['milliseconds'].items()} for v, r in phase.items()}
    result = dict(passed=all(c['passed'] for c in cases), native_to_candidate=cases,
        postprimer_requests_equal=sum(c['passed'] for c in cases), generation_seconds=walls,
        median_generation_native_over_candidate=statistics.median(walls['native']) / statistics.median(walls['split2']),
        uniform_q5=phase, uniform_q5_mean_ms=means,
        mean_target_native_over_candidate=means['native']['target_ms'] / means['split2']['target_ms'],
        source_pins_verified={v:r['source_pins_verified'] for v,r in reports.items()},
        scope='One serial pair on one5090 using24 private near32K contexts and cached forced128-token continuations. '
              'All within/across-engine outputs, stop/cache/input fields, canonical work and physical separation verified. '
              'Full graphs contain a static preinstalled policy; selection counters include capture, not replay counts. '
              'Wall and CUDA phase ratios are short diagnostic observations including submission gaps. '
              'No ADK throughput, sustained useful MFU, same-window energy/bandwidth or zero-loss task-quality qualification.')
    (output / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=result['passed'], matched=result['postprimer_requests_equal'],
        generation_ratio=result['median_generation_native_over_candidate'], target_ratio=result['mean_target_native_over_candidate'])))
    if not result['passed']:
        raise RuntimeError('Native/candidate model output parity gate failed; retain both engines and full comparison')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
