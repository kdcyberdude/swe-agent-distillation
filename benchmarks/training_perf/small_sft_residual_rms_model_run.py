"""Current six-document worker with opt-in SM89 residual/RMS fusion."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

import small_sft_compressed_mlp_scratch_model_run as parent


def rewrite(source):
    source = parent.rewrite(source)
    edits = [
        ('    import small_sft_norm_rope as norm_rope\n',
         '    import small_sft_norm_rope as norm_rope\n    import small_sft_residual_rms_binding as residual_rms\n    import small_sft_residual_rms_capture as state_hashes\n'),
        (', embeddings(torch, gemma, enabled=True) as capacity,',
         ", state_hashes.binding(torch, gemma, output=output, rank=int(os.environ.get('LOCAL_RANK','0')), observe=False), (_residual_scope(residual_rms,torch,gemma)) as _residual_state, embeddings(torch, gemma, enabled=True) as capacity,"),
    ]
    changed = source
    for before,after in edits:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(edits):inverse=inverse.replace(after,before,1)
    assert inverse==source
    return changed


if __name__=='__main__':
    enabled='--residual-rms' in sys.argv
    if enabled:sys.argv.remove('--residual-rms')
    option=sys.argv.index('--compressible-extension')
    extension=Path(sys.argv[option+1]);del sys.argv[option:option+2]
    rank=int(os.environ.get('LOCAL_RANK','0'))
    def scope(binding,torch,gemma):
        return binding.binding(torch,gemma,rank=rank) if enabled else nullcontext(dict(rank=rank,enabled=False,restored=True))
    path=Path(__file__).with_name('small_sft_forward_cache_run.py')
    namespace=dict(__name__='__main__',__file__=str(path),_compressed_extension=extension,
        _residual_scope=scope)
    try:
        exec(compile(rewrite(path.read_text()),__file__+':model','exec'),namespace)
    finally:
        output=Path(sys.argv[sys.argv.index('--output')+1]);output.mkdir(parents=True,exist_ok=True)
        (output/f'rank{rank}.unbind-inputs.json').write_text(json.dumps(namespace.get('_unbind_state'),indent=2)+'\n')
        (output/f'rank{rank}.residual-rms.json').write_text(json.dumps(namespace.get('_residual_state'),indent=2)+'\n')
