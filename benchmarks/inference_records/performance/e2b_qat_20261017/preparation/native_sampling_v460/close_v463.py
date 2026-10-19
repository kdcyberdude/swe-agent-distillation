"""Validate native GPU sampling captures and compare genuinely aligned logit rows."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from inference_adk_qat_attention_probe import sha
from inference_adk_qat_mtp_sampling_readout import frame_points, point_key


def main(output):
    import torch
    from safetensors import safe_open
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    prep = Path(__file__).parent
    close_engine = runpy.run_path(str(prep / 'engine_integrity_v463.py'))['close']
    engines, points, handles, summaries, outputs = {}, {}, {}, {}, {}
    with ExitStack() as stack:
        for label, version in (('A', 461), ('B', 462)):
            engines[label] = close_engine(output / label, label, version)
            spec = json.loads((prep / f'{label}_spec_v{version}.json').read_text())
            work = Path(spec['work']) / 'results'
            result = json.loads((work / 'results.json').read_text())
            assert result['native_sampling_capture'] and not result['performance_qualified']
            profile = json.loads((work / 'profile.json').read_text())
            capture = json.loads((work / 'native_sampling.json').read_text())
            assert capture == profile['native_sampling']
            assert len(capture['records']) == 6 and capture['captured_bytes'] <= capture['limit_bytes'] == 1536 * 2**20
            prompt = json.loads((work / 'input.json').read_text())['prompt_token_ids']
            observed = {r['request_id']:r for r in result['phases'][2]['responses']}
            outputs[label] = result['phases'][2]['responses']
            mapping = engines[label]['reconciliation']['internal_request_ids']
            requests = {internal:observed[external] for external,internal in mapping.items() if external in observed}
            records, point_list, total = [], [], 0
            for record in capture['records']:
                assert record['complete']
                path = work / record['file']
                assert sha(path) == record['sha256'] and path.stat().st_size == record['bytes']
                stream = stack.enter_context(safe_open(path, framework='pt', device='cpu'))
                handles[label, record['index']] = stream
                assert set(stream.keys()) == set(record['tensors'])
                small = {}
                for name, meta in record['tensors'].items():
                    value = stream.get_tensor(name)
                    assert list(value.shape) == meta['shape'] and str(value.dtype) == meta['dtype']
                    total += value.numel() * value.element_size()
                    if name not in ('target_logits', 'draft_logits'):
                        small[name] = value.tolist()
                raw = stream.get_tensor('target_logits')
                assert raw.ndim == 2 and raw.shape[1] == 262144
                readout = frame_points(record, small, requests, prompt, raw.shape[1])
                assert raw.shape[0] == len(readout['points'])
                frame = next(f for f in profile['frames'] if f['index'] == record['frame_index'])
                assert frame['sampling_probe_excluded']
                readout.update(frame_index=record['frame_index'], num_reqs=record['num_reqs'],
                    file=record['file'], sha256=record['sha256'],
                    cached_draft_logit_tensor_present='draft_logits' in stream.keys())
                records.append(readout)
                point_list += readout['points']
            assert total == capture['captured_bytes']
            # The original source's default is greedy proposals; when no cached
            # distribution is present, input token IDs fully identify its point mass.
            summaries[label] = dict(records=records, captured_bytes=total,
                all_active_seeds_and_params_expected=all(r['all_active_params_expected'] for r in records),
                all_active_CPU_GPU_params_equal=all(r['all_active_CPU_GPU_params_equal'] for r in records),
                all_sampled_prefixes_match=all(r['all_sampled_prefixes_match'] for r in records),
                cached_draft_logit_frames=sum(r['cached_draft_logit_tensor_present'] for r in records))
            points[label] = {}
            for point in point_list:
                points[label].setdefault(point_key(point), point)
            (output / label / 'sampling_readout.json').write_text(json.dumps(summaries[label], indent=2) + '\n')
        common = sorted(points['A'].keys() & points['B'].keys(), key=lambda k:(k[1],k[0],k[2]))
        assert common
        comparisons, examples = [], []
        for key in common:
            a, b = (points[label][key] for label in ('A', 'B'))
            left = handles['A', a['frame']].get_slice('target_logits')[a['row']]
            right = handles['B', b['frame']].get_slice('target_logits')[b['row']]
            assert left.dtype == right.dtype and left.shape == right.shape
            finite = torch.isfinite(left) & torch.isfinite(right)
            masks_equal = torch.equal(torch.isfinite(left), torch.isfinite(right))
            x, y = left[finite].double(), right[finite].double()
            assert x.numel()
            diff = y - x
            rms = float(x.square().mean().sqrt())
            changed = int((left != right).sum())
            row = dict(case_index=a['case_index'], absolute_position=a['absolute_position'],
                prediction_index=a['prediction_index'], prefix_sha256=a['prefix_sha256'],
                A_frame=a['frame'], A_row=a['row'], B_frame=b['frame'], B_row=b['row'],
                equal=torch.equal(left, right), changed_values=changed, finite_masks_equal=masks_equal,
                normalized_RMS=float(diff.square().mean().sqrt()) / rms if rms else None,
                max_absolute=float(diff.abs().max()))
            comparisons.append(row)
            if not row['equal'] and len(examples) < 12:
                examples.append(dict(**row, represented_generated_prefix=a['represented_generated_prefix'],
                    A_top16=[(int(i),float(v)) for v,i in zip(*left.float().topk(16),strict=True)],
                    B_top16=[(int(i),float(v)) for v,i in zip(*right.float().topk(16),strict=True)]))
        matched = 0
        differences = []
        for case, (left, right) in enumerate(zip(outputs['A'], outputs['B'], strict=True)):
            a,b = left['output_token_ids'],right['output_token_ids']
            positions = [i for i,(x,y) in enumerate(zip(a,b,strict=True)) if x != y]
            matched += not positions
            differences.append(dict(case_index=case,first_different_token=positions[0] if positions else None,
                                    different_tokens=len(positions)))
        report = dict(capture_integrity_passed=True, source_pins_each={k:r['source_pins_verified'] for k,r in engines.items()},
            completed_requests=sum(r['reconciliation']['completed_requests'] for r in engines.values()),
            sampling=summaries, across_engine_identical_requests=matched, across_engine_output_differences=differences,
            compared_same_prefix_logit_rows=len(common), identical_same_prefix_logit_rows=sum(r['equal'] for r in comparisons),
            logit_comparisons=comparisons, first_differing_logit_examples=examples,
            performance_qualified=False, task_quality_qualified=False, useful_MFU_qualified=False,
            scope='Native GPU sampling-state observation only. Logical request/absolute position/represented '
                  'prefix alignment excludes different unaccepted drafts. It does not establish identical '
                  'cached K/V bytes or identify an upstream kernel. Target logits are original BF16 values '
                  'before sampling parameters. Captured IDs/params and full tensor hashes remain auditable; '
                  'all timings and milestone claims unqualified.')
        assert not torch.cuda.is_initialized()
        (output / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(dict(capture_integrity_passed=True, requests=report['completed_requests'],
            matching_outputs=matched, aligned_logit_rows=len(common),
            identical_logit_rows=report['identical_same_prefix_logit_rows'],
            expected_GPU_params={k:r['all_active_seeds_and_params_expected'] for k,r in summaries.items()})))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
