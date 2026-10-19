"""Unchanged current model with a native residual/RMS input observer."""
import json
import os
from pathlib import Path
import sys

import small_sft_compressed_mlp_scratch_model_run as parent


def rewrite(source):
    source = parent.rewrite(source)
    edits = [
        ('    import small_sft_norm_rope as norm_rope\n',
         '    import small_sft_norm_rope as norm_rope\n    import small_sft_residual_rms_capture as capture\n'),
        (', embeddings(torch, gemma, enabled=True) as capacity,',
         ", capture.binding(torch, gemma, output=output, rank=int(os.environ.get('LOCAL_RANK','0'))) as _rms_capture_state, embeddings(torch, gemma, enabled=True) as capacity,"),
    ]
    changed = source
    for before,after in edits:
        assert changed.count(before)==1,before
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(edits):inverse = inverse.replace(after,before,1)
    assert inverse==source
    return changed


if __name__=='__main__':
    option = sys.argv.index('--compressible-extension')
    extension = Path(sys.argv[option+1])
    del sys.argv[option:option+2]
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace = dict(__name__='__main__',__file__=str(path),_compressed_extension=extension)
    try:
        exec(compile(rewrite(path.read_text()),__file__+':capture','exec'),namespace)
    finally:
        output = Path(sys.argv[sys.argv.index('--output')+1]);output.mkdir(parents=True,exist_ok=True)
        rank = os.environ.get('LOCAL_RANK','0')
        (output/f'rank{rank}.unbind-inputs.json').write_text(json.dumps(namespace.get('_unbind_state'),indent=2)+'\n')
        report = output/'result.json'
        if rank=='0' and report.exists():
            result = json.loads(report.read_text())
            result['diagnostic_timing'] = True
            result['measurement_scope'] += '; native operand capture diagnostic, no MFU claim'
            report.write_text(json.dumps(result,indent=2)+'\n')
