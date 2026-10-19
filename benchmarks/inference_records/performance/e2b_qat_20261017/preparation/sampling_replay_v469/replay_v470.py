"""CPU-only semantic draw reconstruction on independently verified captures."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[6]
BASE = ROOT / 'benchmarks/inference_records/performance/e2b_qat_20261017'
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from inference_adk_qat_sampling_replay import noise


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def used_point(records, case, position, final):
    for record in records:
        emitted = next((r for r in record['emitted'] if r['case_index'] == case
            and r['offset'] <= position < r['offset'] + len(r['sampled'])), None)
        if emitted is None:
            continue
        for point in record['points']:
            if point['case_index'] != case or point['prediction_index'] != position:
                continue
            if point['represented_generated_prefix'] != final[:position]:
                continue
            assert emitted['sampled'][position-emitted['offset']] == final[position]
            # Only the final emitted token is the residual/bonus draw.
            if position != emitted['offset'] + len(emitted['sampled']) - 1:
                return None
            proposal = next((p['represented_generated_prefix'][-1] for p in record['points']
                if p['case_index'] == case and p['row'] == point['row'] + 1
                and p['absolute_position'] == point['absolute_position'] + 1), None)
            if proposal is None:
                return None  # Bonus and uncaptured proposals stay out of this cohort.
            state = next(s for s in record['active_states'] if s['case_index'] == case)
            assert state['CPU_GPU_equal'] and state['expected_sampling_params']
            return dict(point=point, proposal=proposal, record=record, state=state['GPU'],
                actual_output=final[position])
    return None


def main(output):
    import numpy as np
    import torch
    from safetensors import safe_open
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    audit_path = BASE / 'runs_native_sampling_CPU_v463/worker/results/comparison.json'
    audit = json.loads(audit_path.read_text())
    assert audit['capture_integrity_passed'] and audit['completed_requests'] == 240
    finals, work = {}, {}
    for label, version in (('A',461), ('B',462)):
        spec = json.loads((BASE / f'preparation/native_sampling_v460/{label}_spec_v{version}.json').read_text())
        work[label] = Path(spec['work']) / 'results'
        phases = json.loads((work[label] / 'phases.json').read_text())
        finals[label] = phases[2]['responses']
    cases, tensors, draws, inputs = [], {}, {}, []
    with ExitStack() as stack:
        for difference in audit['across_engine_output_differences']:
            case, position = difference['case_index'], difference['first_different_token']
            if position is None:
                continue
            points = {label:used_point(audit['sampling'][label]['records'], case, position,
                finals[label][case]['output_token_ids']) for label in ('A','B')}
            if any(p is None for p in points.values()):
                continue
            a,b = (points[label] for label in ('A','B'))
            if a['point']['prefix_sha256'] != b['point']['prefix_sha256'] or a['proposal'] != b['proposal']:
                continue
            assert a['point']['absolute_position'] == b['point']['absolute_position']
            rows = {}
            for label, p in points.items():
                record, state = p['record'], p['state']
                file = work[label] / record['file']
                if (label,record['frame_index']) not in tensors:
                    assert sha(file) == record['sha256']
                    tensors[label,record['frame_index']] = stack.enter_context(safe_open(file,framework='pt',device='cpu'))
                    inputs.append(dict(path=str(file), sha256=record['sha256'], bytes=file.stat().st_size))
                raw = tensors[label,record['frame_index']].get_slice('target_logits')[p['point']['row']]
                assert raw.dtype == torch.bfloat16 and raw.shape == (262144,)
                logits = raw.float().numpy() / np.float32(state['temperature'])
                probabilities = np.exp(logits.astype(np.float64) - float(logits.max()))
                probabilities /= probabilities.sum()
                key = (state['seeds'],p['point']['absolute_position'],len(logits))
                if key not in draws:
                    draws[key] = (noise(*key), noise(*key,use_fp64=True))
                logits[p['proposal']] = -np.inf  # Original one-hot non-bonus residual.
                scores32 = logits + draws[key][0]
                scores64 = logits.astype(np.float64) + draws[key][1]
                winner32, winner64 = int(scores32.argmax()), int(scores64.argmax())
                best2 = np.sort(np.partition(scores32, -2)[-2:])
                mass = float(probabilities[winner32])
                rows[label] = dict(frame=record['frame_index'], row=p['point']['row'],
                    actual=p['actual_output'], winner_FP32=winner32, winner_FP64_logs=winner64,
                    matches_actual=winner32 == winner64 == p['actual_output'],
                    winner_original_target_mass=mass, top_p_complement=1-state['top_p'],
                    winner_mass_exceeds_entire_top_p_removed_mass=mass > 1-state['top_p'],
                    unfiltered_residual_Gumbel_score_gap=float(best2[1]-best2[0]),
                    seed=state['seeds'], temperature=state['temperature'], top_p=state['top_p'],
                    raw_top8=[(int(i),float(raw[int(i)])) for i in np.argsort(probabilities)[-8:][::-1]])
            cases.append(dict(case_index=case, first_difference=position,
                absolute_position=a['point']['absolute_position'],
                prefix_sha256=a['point']['prefix_sha256'], same_next_proposal=a['proposal'], rows=rows))
    passed = bool(cases) and all(r['matches_actual'] and r['winner_mass_exceeds_entire_top_p_removed_mass']
        for c in cases for r in c['rows'].values())
    report = dict(semantic_draws_reproduced=passed, matched_prefix_cases=len(cases),
        draws=sum(len(c['rows']) for c in cases), inputs=inputs, audit_sha256=sha(audit_path), cases=cases,
        scope='CPU source-based semantic reconstruction of actual first divergent non-bonus draws. '
              'Unfiltered residual argmax uses the same integer Philox stream and FP32 uniforms. '
              'Winning target mass exceeds the entire5percent top-p removal budget. '
              'CPU FP32/FP64 logarithms are not a bitwise GPU transcendental/processed-mask proof. '
              'Default absence of additional penalties/bias/reasoning transforms is inferred from '
              'the original phase SamplingParams and source; processed logits were not captured. '
              'Matching draws supports sensitivity to upstream native logits, not a kernel cause '
              'or quality verdict. No sampling, arithmetic, precision or serving policy change.')
    assert not torch.cuda.is_initialized()
    (output / 'replay.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('semantic_draws_reproduced','matched_prefix_cases','draws')}))
    assert passed, 'Retain reconstruction mismatch; do not change native sampling'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
