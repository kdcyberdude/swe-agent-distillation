"""Original retained local512 FP32 gates and native shared-K/V layout screen."""
import argparse
import importlib.util
import inspect
import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inspect_actual(parent, capture):
    metadata = json.loads((capture / 'metadata.json').read_text())
    if not (metadata['closed'] and metadata['layer'] == 1 and metadata['length'] == 32212
            and metadata['window'] == 512 and metadata['scale'] == 1. and metadata['dropout'] == 0.
            and metadata['mask_layout'] == 'torch.sparse_csr' and len(metadata['mask_rows']) == 20):
        raise ValueError('Closed actual current local1 causal512 capture required')
    pins = {name: parent.sha(capture / name) for name in
            ('operands.safetensors', 'mask-rows.safetensors', 'metadata.json')}
    if (pins['operands.safetensors'] != metadata['sha256']
            or pins['mask-rows.safetensors'] != metadata['mask_rows_sha256']
            or parent.sha(parent.OPERATION) != parent.OPERATION_SHA):
        raise ValueError('Fresh fixture or original reference source changed')
    with (capture / 'operands.safetensors').open('rb') as stream:
        header = json.loads(stream.read(struct.unpack('<Q', stream.read(8))[0]))
    shapes = {'query': [1, 8, 32212, 256], 'key': [1, 1, 32212, 256],
              'value': [1, 1, 32212, 256], 'output': [1, 32212, 8, 256],
              'upstream_gradient': [1, 32212, 8, 256]}
    if set(header) != set(shapes) or any(header[name]['shape'] != shape
            or header[name]['dtype'] != 'BF16' or metadata[name]['shape'] != shape
            or metadata[name]['dtype'] != 'torch.bfloat16' for name, shape in shapes.items()):
        raise ValueError('Original BF16 actual local operand shapes required')
    # Only adapt the loader's metadata layout. The original reference, mask
    # reconstruction, represented-input comparisons and numerical policy stay.
    converted = dict(layer1=dict(incoming=metadata['upstream_gradient'],
                     inputs={name: metadata[name] for name in ('query', 'key', 'value', 'output')}))
    return converted, header, pins


def rewrite(source):
    edits = [
        ('window=operation.create(torch,enabled=True)', 'window=_current_flash(torch,mask=mask,enabled=True)'),
        ("functions={'window':window}", "functions={'current_flash':window,'direct_native_gqa':_direct_gqa(torch,mask=mask,enabled=True)}\n    current_values=None\n    byte_checks={}"),
        ('        del candidate\n', '''        if family=='current_flash':
            current_values=candidate
        else:
            def identical(a,b):return torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
            byte_checks['current_vs_GQA']={k:identical(candidate[k],current_values[k]) for k in candidate}
            for label,fn,values in [('current_repeat',window,current_values),('GQA_repeat',fn,candidate)]:
                repeated={k:v.cpu() for k,v in execute(fn).items()}
                byte_checks[label]={k:identical(repeated[k],values[k]) for k in values}
        del candidate
'''),
        ('            for _ in range(2):', "            for _ in range(2 if name=='native' else 7):"),
        ('    payload=json.dumps(result,indent=2)',
         "    result.update(byte_checks=byte_checks,installed_torch_revision=torch.version.git_version,layout_scope='Current8repeatedKVheads vs direct1sharedKVhead; actualstoredinputstrides restored. Native perheadBF16gradients/sum retained by pinnedTorch implementation. Operationonly, no model/MFU/qualityclaim.')\n    payload=json.dumps(result,indent=2)"),
    ]
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact original retained local attention probe required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('Local GQA probe source inverse failed')
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    parent = load(HERE / 'research/sft_mfu_20261013/attention_probe.py', 'local_gqa_reference')
    metadata, header, pins = inspect_actual(parent, args.capture)
    current = load(HERE / 'small_sft_flash_attention.py', 'local_gqa_control')
    candidate = load(HERE / 'small_sft_local_gqa.py', 'local_gqa_candidate')
    scope = {**vars(parent), '_current_flash': current.create, '_direct_gqa': candidate.create,
             'FIXTURE': args.capture, 'PINS': pins, 'inspect_fixture': lambda: (metadata, header)}
    exec(compile(rewrite(inspect.getsource(parent.run)), __file__ + ':probe', 'exec'), scope)
    scope['run'](args.output)
    result = json.loads((args.output / 'result.json').read_text())
    if not all(result['per_family_pass'][name] for name in ('current_flash', 'direct_native_gqa')):
        raise RuntimeError('Current and direct native GQA must both pass the original operation gates')


if __name__ == '__main__':
    main()
