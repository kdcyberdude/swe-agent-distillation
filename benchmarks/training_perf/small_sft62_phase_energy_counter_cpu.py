"""CPU full-counter/RAM source ownership and genuine/unmeasured energy schema guards."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__=='__main__':
    text=replace_exact(Path(original.__file__).read_text(),[
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_phase_energy_counters.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'CPU2 fullobserver inverse/originalRAM producer owner restoration andphasepolicy schema: allnativehashes/updateNVMLsource retained, rejectfabricatedphaseenergy. Originalfullcounter10ms/cadence/guards/energy/state checks unchanged; no GPU600claim')])
    exec(compile(text,__file__+':CPU','exec'),globals())
