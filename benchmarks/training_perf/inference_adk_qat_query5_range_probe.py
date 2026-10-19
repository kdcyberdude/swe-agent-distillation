"""Extend the qualified five-query operation to every5090 batch from64to128."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path

import inference_adk_qat_query5_probe as original

ORIGINAL_SHA256 = '13b07aa9804bb74647ac46dbf11ded5097baa23f34f10b0c96b4c84ffadfa1be'


def worker_source():
    path = Path(original.__file__)
    if hashlib.sha256(path.read_bytes()).hexdigest() != ORIGINAL_SHA256:
        raise ValueError('Qualified five-query worker source changed')
    source = inspect.getsource(original.worker)
    extra = """    for label,counts in (
            ('mixed_queries64',[1+i%5 for i in range(64)]),
            ('padded_q5_64_of128',[5]*64+[0]*64)):
        lengths=[n-59+(i%60) if count else 0 for i,count in enumerate(counts)]
        rows=torch.tensor([r for length,count in zip(lengths,counts,strict=True)
            for r in range(length-count,length)])
        check(label,lengths,counts,q0[rows].reshape(-1,8,512).cuda(),
            key,value,table[:len(lengths)],exact[rows-(n-64)],False)
"""
    replacements = (
        ('prop=torch.cuda.get_device_properties(0);validate_device_identity(prop,visible)',
         'prop=torch.cuda.get_device_properties(0);validate_device_identity(prop,visible)\n'
         '    assert (prop.major,prop.minor)==(12,0)'),
        ('for contexts in (64,80,128):', 'for contexts in range(64,129):'),
        ("save_file(saved,output/'sampled_outputs.safetensors')",
         "save_file(saved,output/('sampled_'+label+'.safetensors')); saved.clear()"),
        ("    lengths=[17,18,31,32,33,255,256,257];counts=[2,5,3,2,5,3,2,5]",
         extra + "    lengths=[17,18,31,32,33,255,256,257];counts=[2,5,3,2,5,3,2,5]"),
        ('passed=len(reports)==9', 'passed=len(reports)==73'),
        ("operation='global_five_query_M32'", "operation='global_five_query_M32_range'"),
        ("sampled_outputs_sha256=sha(output/'sampled_outputs.safetensors')",
         "sampled_output_files={p.name:sha(p) for p in sorted(output.glob('sampled_*.safetensors'))}"),
        ('controls;64/80/128 physically disjoint ', 'controls;all65counts64..128 physically disjoint '),
    )
    derived = source
    for before, after in replacements:
        if derived.count(before) != 1:
            raise ValueError('Five-query derivation anchor changed: ' + before)
        derived = derived.replace(before, after)
    restored = derived
    for before, after in reversed(replacements):
        if restored.count(after) != 1:
            raise ValueError('Five-query inverse anchor changed')
        restored = restored.replace(after, before)
    if restored != source:
        raise ValueError('Undeclared five-query operation change')
    compile(derived, '<query5-range-worker>', 'exec')
    return derived


def compiled_worker():
    namespace = dict(vars(original))
    exec(compile(worker_source(), '<query5-range-worker>', 'exec'), namespace)
    return namespace['worker']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--spec', type=Path)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        compiled_worker()(args.capture, args.reference, args.output)
    else:
        original.run(json.loads(args.spec.read_text()), args.output, worker_script=Path(__file__).name)
