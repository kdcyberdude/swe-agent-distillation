"""Reuse the frozen one-pass scanner with an explicit original6 step contract."""
import hashlib
from pathlib import Path

PARENT = Path(__file__).with_name('sft31-current-GPU-accum-full-update1-resume-20261010-tensor-integrity-reader-v1.py')
PARENT_SHA = '1c35b6510a5131f763ea638953572ce247f6f37ffe63c84996c8f01872d9452b'
SEAMS = (
    ("new = 'actual[\"scalar\"] == 1'", "new = 'actual[\"scalar\"] == 6'"),
    ("budget.count(len(data) + Path(__file__).stat().st_size + args.root_review.stat().st_size)",
     "budget.count(len(data) + Path(__file__).stat().st_size + args.root_review.stat().st_size + _parent_source_bytes)"),
    ("schema='GPU_accum_update1_single_pass_tensor_integrity_v1'", "schema='GPU_accum_original6_single_pass_tensor_integrity_v1'"),
    ("source_provider=review['provider'], metadata_closure=review['metadata_closure']",
     "source_provider=review['provider'], metadata_closure=review['metadata_closure'], parent_source=_parent_source_ref"),
    ("CLOSED_GPU_ACCUM_UPDATE1_FINITE_ADAM1_AND_TERMINAL_SHARDS_PASS_ALL_QUALIFICATION_HELD",
     "CLOSED_GPU_ACCUM_ORIGINAL6_FINITE_ADAM6_AND_TERMINAL_SHARDS_PASS_ALL_QUALIFICATION_HELD"),
    ("GPU_ACCUM_UPDATE1_TENSOR_INTEGRITY_HELD", "GPU_ACCUM_ORIGINAL6_TENSOR_INTEGRITY_HELD"),
    ("all1320_Adam_step_scalars_exactly1=True", "all1320_Adam_step_scalars_exactly6=True"),
)

def main():
    data = PARENT.read_bytes()
    assert len(data) < 32*2**20 and hashlib.sha256(data).hexdigest() == PARENT_SHA
    original = data.decode(); source = original
    for old, new in SEAMS:
        assert source.count(old) == 1
        source = source.replace(old, new)
    inverse = source
    for old, new in reversed(SEAMS):
        assert inverse.count(new) == 1
        inverse = inverse.replace(new, old)
    assert inverse == original
    scope = {'__file__': str(Path(__file__).resolve()), '__name__': 'private_original6_integrity',
             '_parent_source_bytes': len(data),
             '_parent_source_ref': {'path': str(PARENT), 'bytes': len(data), 'sha256': PARENT_SHA}}
    exec(compile(source, __file__ + ':seven_explicit_contract_seams', 'exec'), scope)
    scope['main']()

if __name__ == '__main__':
    main()
