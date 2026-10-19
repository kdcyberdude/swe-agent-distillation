"""CPU-only diagnostic for two already-captured E2B state reports.

Equality does not prove equality of past GPU inputs, KV contents, temporary
attributes, arithmetic order, request scheduling, or generation quality.
"""
import argparse
import hashlib
import json
from pathlib import Path


def tensor_map(report):
    result = {}
    for row in report['tensors']:
        key = row['kind'] + ':' + row['name']
        if key in result:
            raise ValueError('Duplicate registered tensor identity: ' + key)
        for field in ('dtype', 'shape', 'stride', 'bytes', 'sha256'):
            if field not in row:
                raise ValueError('Incomplete registered tensor record')
        result[key] = row
    if not result:
        raise ValueError('No registered tensors observed')
    return result


def differences(a, b, prefix=''):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(a.keys() | b.keys()):
            path = prefix + '/' + key
            if key not in a or key not in b:
                out.append(dict(path=path, native_present=key in a, API_present=key in b))
            else:
                out.extend(differences(a[key], b[key], path))
        return out
    return [] if a == b else [dict(path=prefix, native=a, API=b)]


def compare(native, api):
    for report in (native, api):
        identity = report['identity']
        if (identity['uuid'], identity['dtype'], identity['quantization'], identity['context_length'], identity['seed']) != (
            'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67', 'torch.bfloat16', None, 32768, 42):
            raise ValueError('Require actual original BF16 GPU1 E2B reports')
        if identity['enforce_eager'] or (identity['tensor_parallel'], identity['pipeline_parallel']) != (1, 1):
            raise ValueError('Require original compiled TP1 PP1 controls')
    a, b = tensor_map(native), tensor_map(api)
    shared = sorted(a.keys() & b.keys())
    tensor_differences = []
    for key in shared:
        changed = [field for field in ('dtype', 'shape', 'stride', 'bytes', 'sha256') if a[key][field] != b[key][field]]
        if changed:
            tensor_differences.append(dict(tensor=key, changed_fields=changed))
    logical = {}
    for name, report in [('native', native), ('API', api)]:
        rows = report['logical_input']['matching_slots']
        logical[name] = dict(matching_slots=len(rows), any_consumed_prefix_matches=any(
            r['own_prompt_and_consumed_response_prefix_match'] for r in rows),
            runtime=report['settings'].get('runtime'))
    return dict(state_comparison_complete=True, promoted=False,
        registered_tensor_sets_equal=a.keys() == b.keys(),
        registered_tensor_values_and_representation_equal=a.keys() == b.keys() and not tensor_differences,
        native_only=sorted(a.keys()-b.keys()), API_only=sorted(b.keys()-a.keys()),
        tensor_differences=tensor_differences, shared_registered_tensors=len(shared),
        settings_differences=differences(native['settings'], api['settings']),
        native_source_differences=differences(native['native_source_sha256'], api['native_source_sha256']),
        public_model_file_differences=differences(native['public_model_file_sha256'], api['public_model_file_sha256']),
        logical_buffers=logical,
        scope='Diagnostic only. Caller must first independently prove exact original native9/API6 reproduction and provenance. Registered tensor hashes exclude unregistered attributes, KV/state allocations, workspace, per-layer embeddings and past GPU inputs. Buffer equality across two different generated sequences is not required. No quality or causal-root-cause promotion.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native', type=Path); parser.add_argument('api', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare(json.loads(args.native.read_text()), json.loads(args.api.read_text()))
    result['source_sha256'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.native, args.api, Path(__file__)]}
    args.output.write_text(json.dumps(result, indent=2)+'\n')
