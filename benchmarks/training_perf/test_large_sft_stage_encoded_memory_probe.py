import ast
from types import CodeType

from benchmarks.training_perf import large_sft_stage_encoded_memory_probe as probe
from benchmarks.training_perf import large_sft_checkpoint_scalars as canonical


def test_bootstrap_keeps_checkpoint_first_scales_and_actual_stage_geometry():
    source=probe.source();ast.parse(source)
    assert "card in (0,3,4)" in source
    assert "cap=(28 if card==0 else 22)*2**30" in source
    assert "sum(i%6==5 for i in plan['selected_layer_indices'])" in source
    assert "for index in plan['selected_layer_indices']" in source
    compiled=canonical.probe_compile(source,'stage_memory_bootstrap','exec')
    assert compiled.co_name=='<module>'
    bootstrap=next(c for c in compiled.co_consts if isinstance(c,CodeType) and c.co_name=='run')
    assert '_verify_checkpoint_scalars' in bootstrap.co_names
    assert probe._stage.two_documents is probe.operation
    assert probe._stage.source is probe.source and probe._run.__globals__['stage'] is probe._stage


def test_stage_ranges_and_native_cache_host_sizes_stay_below_40GiB():
    host_slots={0:40,3:39,4:35}
    assert probe.STAGES=={0:(9,20),3:(20,29),4:(41,48)}
    for card,(first,last) in probe.STAGES.items():
        size=sum(host_slots[card]*1024*(10752+(0 if layer in probe.pipeline.GPU_MLP else 48384))*2 for layer in range(first,last))
        assert size<40*2**30
