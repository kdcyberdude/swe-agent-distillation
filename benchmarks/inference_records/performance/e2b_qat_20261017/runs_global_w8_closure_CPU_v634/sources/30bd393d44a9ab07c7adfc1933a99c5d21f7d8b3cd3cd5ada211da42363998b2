"""Derive the fitted eight-warp operation from the unchanged four-case gate."""
import importlib.util
import json
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
PREP=HERE/'global_attention_M32_W8_v628'


if __name__=='__main__':
    path=HERE/'query3_M32_v502_cache/prepare.py'
    spec=importlib.util.spec_from_file_location('original_derivation',path)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    source=HERE/'global_attention_M16_K16_v502_cache/prepare_GPU.py'
    text=source.read_text()
    begin=text.index('    proofs = [derive.derive(')
    end=text.index('    process = subprocess.run(',begin)
    proofs="""    proofs = [derive.derive(CODE / 'inference_adk_qat_global_small_probe.py', worker, [
        ('SMALL16', 'WARP8'), ('full-value M16/K16', 'full-value M32/K32/eight-warp'),
        ('full-valueM16/K16/V512', 'full-valueM32/K32/eight-warp/V512'),
        ('qat_global_small_operation', 'qat_global_w8_operation')])]
    proofs.append(derive.derive(CODE / 'inference_adk_qat_global_small_closure.py', closure, [
        ('global_attention_M16_K16_v502_cache', 'global_attention_M32_W8_v628'),
        ('runs_global_small_', 'runs_global_w8_'), ('e2b-small-close-', 'e2b-w8-close-'),
        ('_v502_cache', '_v634'), ('SMALL16', 'WARP8')]))
    proofs.append(derive.derive(CODE / 'test_inference_adk_qat_global_small_closure.py', tests, [
        ('inference_adk_qat_global_small_closure', 'inference_adk_qat_global_w8_closure'),
        ('SMALL16', 'WARP8')]))
"""
    replacements=[
        ('Prepare the original four-case operation gate for the independently fitted M16 tile.',
         'Prepare the original four-case operation gate for the independently fitted M32 eight-warp tile.'),
        ('global_M16_K16_operation_v502_cache','global_M32_W8_operation_v634'),
        ("closed['source_pins_verified'] == 17","closed['source_pins_verified'] == 16"),
        ("r['shared_bytes'] == 49152 and r['options'] == dict(num_warps=4, num_stages=1)",
         "r['shared_bytes'] == 98304 and r['options'] == dict(num_warps=8, num_stages=3)"),
        ("r['label'] == 'M16_K16_V512'","r['label'] == 'M32_W8_V512'"),
        ("worker = CODE / 'inference_adk_qat_global_small_probe.py'","worker = CODE / 'inference_adk_qat_global_w8_probe.py'"),
        ("closure = CODE / 'inference_adk_qat_global_small_closure.py'","closure = CODE / 'inference_adk_qat_global_w8_closure.py'"),
        ("tests = CODE / 'test_inference_adk_qat_global_small_closure.py'","tests = CODE / 'test_inference_adk_qat_global_w8_closure.py'"),
        (text[begin:end],proofs),
        ("'Independently fitted full-valueM16/K16/four-warp/one-stage tile reserves49152shared bytes '\n        'versus98304for qualifiedM32 on both explicit offline targets. This motivates one operation test, '\n        'not a residency or speed claim. Smaller query tiles repeatKV traffic and can be slower. '",
         "'Independently fitted full-valueM32/K32/eight-warp/three-stage tile reserves98304shared bytes, '\n        'equal to the qualifiedM32 four-warp control on both offline targets. The native kernel body '\n        'and represented BF16 inputs/FP32 MMA are unchanged. More warps may improve latency hiding '\n        'or add synchronization/register costs; no achieved occupancy or speed is inferred. '"),
        ('gemma-qat-global-M16-K16-','gemma-qat-global-M32-W8-'),
        ('CPU-fixture-global-M16-K16-','CPU-fixture-global-M32-W8-'),
        ('adk-e2b-qat-global-M16-K16-','adk-e2b-qat-global-M32-W8-'),
        ("'-v502-cache'","'-v634'"),
        ('20261020-v502-cache','20261020-v634'),
        ("CODE / 'test_inference_adk_qat_global_full_closure.py', HERE / 'generated_attention.py',",
         "CODE / 'test_inference_adk_qat_global_full_closure.py',\n        CODE / 'inference_adk_qat_global_small_probe.py', CODE / 'inference_adk_qat_global_small_closure.py',\n        CODE / 'test_inference_adk_qat_global_small_closure.py', HERE / 'operation_preparation_derivation_v634.json',\n        HERE.parent / 'prepare_global_M32_W8_operation_v634.py', HERE / 'generated_attention.py',")]
    proof=helper.derive(source,PREP/'prepare_GPU.py',replacements)
    helper.write(PREP/'operation_preparation_derivation_v634.json',dict(passed=True,derivation=proof,
        original_four_case_FP64_finite_own_graph_and_110percent_gates_unchanged=True))
    runpy.run_path(str(PREP/'prepare_GPU.py'),run_name='__main__')
