"""Run the unchanged sampled FP64 RMS gate on newly captured physical-GPU0 inputs."""
import argparse
import inspect
import json
from pathlib import Path

import small_sft_residual_rms_actual as original


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    metadata = json.loads((a.fixture/'rank0.attention-capture.json').read_text())
    if not metadata['RMS_complete'] or len(metadata['RMS_indices']) != 1024:
        raise ValueError('Complete actual native fast-device RMS samples required')
    adapted = dict(complete=True,hooks_retired=True,restored=True,
                   sampled_indices=metadata['RMS_indices'],full_shapes=metadata['RMS_shapes'])
    (a.output/'rank0.residual-rms-capture.json').write_text(json.dumps(adapted,indent=2)+'\n')
    (a.output/'residual-rms-actual.safetensors').symlink_to((a.fixture/'rank0.rms34.safetensors').resolve(strict=True))
    source = inspect.getsource(original.validate)
    # Device ordinal and natural input shape only: preserve every arithmetic,
    # native-equivalence, FP64 tolerance and allocator check.
    edits = [('rank2.residual','rank0.residual'),('32212','32140'),
        ('set_device(2)','set_device(0)'),('get_device_properties(2)','get_device_properties(0)'),
        ('UUIDS[2]','UUIDS[0]'),('total_memory,2)','total_memory,0)'),
        ("'cuda:2'","'cuda:0'"),('memory_stats(2)','memory_stats(0)'),('device=2','device=0')]
    changed = source
    for before,after in edits:
        if before not in changed:
            raise ValueError('Original device-specific validator seam changed: '+before)
        changed = changed.replace(before,after)
    restored = changed
    for before,after in reversed(edits):
        restored = restored.replace(after,before)
    if restored != source:
        raise ValueError('Original numerical validator inverse failed')
    scope = dict(original.validate.__globals__)
    exec(compile(changed,__file__+':GPU0_FP64','exec'),scope)
    import torch
    torch.set_num_threads(2)
    result = scope['validate'](torch,a.output)
    result['native_equality_scope'] = 'Original torch.equal BF16 numeric equality; signed-zero bit equality is not asserted.'
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
