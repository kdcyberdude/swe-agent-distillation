"""Own the qualified attention stores plus five compressed dense-MLP stores."""
from pathlib import Path

source = Path(__file__).with_name('small_sft_compressible_binding.py').read_text()
EDITS = [
    ('import small_sft_compressible_binding as owner','import small_sft_compressed_mlp_scratch_binding as owner'),
    ('state = dict(rank=rank,provider=None,allocation_cap_bytes=cap,',
     'state = dict(rank=rank,provider=None,allocation_cap_bytes=cap,MLP_calls=0,MLP_rows=0,MLP_capacity=0,'),
    ("state['provider'] is not None and clean['verified_compressed_allocations']==3",
     "state['provider'] is not None and state['MLP_calls']>0 and clean['verified_compressed_allocations']==8"),
    ('Allocation-only P/dS BF16 and dK/dV FP32 scratch.',
     'Allocation-only P/dS BF16 and dK/dV FP32 scratch plus five BF16 dense-MLP stores.'),
]
changed = source
for before,after in EDITS:
    if changed.count(before)!=1:raise ValueError('Exact current compressed-storage ownership required')
    changed = changed.replace(before,after,1)
inverse = changed
for before,after in reversed(EDITS):inverse = inverse.replace(after,before,1)
if inverse!=source:raise ValueError('Combined storage ownership inverse failed')
exec(compile(changed,__file__+':owner','exec'),globals())
