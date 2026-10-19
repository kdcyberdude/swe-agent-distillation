"""Locate the retained CPU expression-vs-Function FP64 discrepancy, without CUDA."""
import argparse
import json
from pathlib import Path


if __name__ == '__main__':
    import torch
    import test_small_sft_late_rms as proof
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    original = torch.equal
    rows = []
    def record(left, right):
        result = original(left, right)
        if not result:
            error = left.double()-right.double()
            rows.append(dict(shape=list(left.shape), dtype=str(left.dtype),
                different=int((left != right).count_nonzero()), max_absolute_error=float(error.abs().max()),
                relative_L2=float(error.norm()/left.double().norm()),
                error_over_epsilon=float(error.abs().max()/torch.finfo(left.dtype).eps)))
        return result
    torch.equal = record
    try:
        try:
            proof.test_full_forward_and_all_input_gradients_exact_with_roots_and_sac(torch.float64)
        except AssertionError:
            assert rows, 'The retained failure must reproduce to locate it'
    finally:
        torch.equal = original
    (output/'result.json').write_text(json.dumps(dict(rows=rows,scope='Retained CPU literal RMS expression compared against a custom autograd boundary in residual checkpoint chain; not actual CUDA RMS. Thresholds unchanged and no GPU candidate admitted.'),indent=2)+'\n')
