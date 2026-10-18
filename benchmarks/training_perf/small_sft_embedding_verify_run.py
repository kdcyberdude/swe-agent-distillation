"""Diagnostic full-coordinate PLE cache verification inside real training updates."""
from pathlib import Path
import json
import os
import runpy
import sys


if __name__ == '__main__':
    import torch
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    from small_sft_frozen_embeddings import binding

    checks = dict(calls=0, coordinates=0, all_bit_exact=True,
                  scope='Diagnostic fresh CPU-table lookup plus original GPU BF16 scaling on every cache call; includes real update inputs and cache hits. Verification overhead is not an unobserved performance result.')
    with binding(torch, gemma, enabled=True) as state:
        owned = gemma.Gemma4TextScaledWordEmbedding.forward

        def verified(module, ids):
            output = owned(module, ids)
            if module.embedding_dim == 8960:
                with torch.no_grad():
                    fresh = torch.nn.functional.embedding(ids.detach().cpu(),
                        module.weight, module.padding_idx).to(output.device)
                    fresh = fresh * module.embed_scale.to(device=output.device, dtype=output.dtype)
                    exact = torch.equal(output.view(torch.uint8), fresh.view(torch.uint8))
                checks['calls'] += 1
                checks['coordinates'] += output.numel()
                checks['all_bit_exact'] = checks['all_bit_exact'] and exact
                if not exact:
                    raise RuntimeError('Cached PLE values differ from preserved frozen table')
            return output

        gemma.Gemma4TextScaledWordEmbedding.forward = verified
        try:
            runpy.run_path(str(Path(__file__).with_name('small_sft_bf16_balanced_run.py')), run_name='__main__')
        finally:
            gemma.Gemma4TextScaledWordEmbedding.forward = owned
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    (output / f"rank{os.environ['LOCAL_RANK']}.PLE-verification.json").write_text(
        json.dumps(dict(cache=state, checks=checks), indent=2) + '\n')
