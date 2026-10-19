"""The extra key is masked; source rewrite preserves all attention semantics."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import large_gspo_prefill as base
import large_gspo_prefill_aligned as aligned


def candidate():
    path = Path(base.__file__)
    namespace = {**vars(base), '__file__':str(path)}
    exec(compile(aligned.rewrite(path.read_text()), str(path)+':aligned', 'exec'), namespace)
    return namespace


def test_aligned_spans_keep_exactly_the_original_visible_keys():
    namespace = candidate()
    for length in (129, 1037, 31488):
        for start in sorted({0, min(512,length-1), min(1024,length-1), min(1536,length-1),
                             (length//1024)*512, ((length-1)//512)*512}):
            start = start//512*512
            end = min(start+512,length)
            first,last = namespace['key_span'](start,end)
            assert first % 512 == 0 and last == end
            rows = torch.arange(start,end)[:,None]
            cols = torch.arange(length)[None,:]
            visible = (cols<=rows)&(cols>rows-1024)
            assert not bool(visible[:,:first].any() or visible[:,last:].any())
            if first:
                assert not bool(visible[:,first].any())
            assert torch.equal(visible[:,first:last],
                (torch.arange(first,last)[None,:]<=rows)&(torch.arange(first,last)[None,:]>rows-1024))


def test_aligned_cpu_output_matches_full_key_fp64_reference():
    namespace = candidate()
    torch.manual_seed(3407)
    length = 1543
    q,k,v = [torch.randn(1,heads,length,8,dtype=torch.float64)/4 for heads in (32,16,16)]
    positions = torch.arange(length)
    mask = ((positions[None,:]<=positions[:,None])&(positions[None,:]>positions[:,None]-1024))[None,None]
    with torch.no_grad():
        actual = namespace['local_prefill'](torch,q,k,v)
        expected = torch.cat([torch.nn.functional.scaled_dot_product_attention(
            q[:,h:h+8],k[:,h//2:(h+8)//2].repeat_interleave(2,1),
            v[:,h//2:(h+8)//2].repeat_interleave(2,1),attn_mask=mask,scale=1.).transpose(1,2)
            for h in range(0,32,8)],dim=2)
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    with pytest.raises(ValueError,match='Exact bounded-key'):
        aligned.rewrite('upstream changed')
