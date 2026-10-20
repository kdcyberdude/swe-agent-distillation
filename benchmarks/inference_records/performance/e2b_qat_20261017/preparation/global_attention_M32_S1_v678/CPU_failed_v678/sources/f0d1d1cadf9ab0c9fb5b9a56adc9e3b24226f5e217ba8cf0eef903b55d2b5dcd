"""Prepare one lower-depth pipeline compile using the original device-hidden gate."""
import importlib.util
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
PREP=HERE/'global_attention_M32_S1_v678'


if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('derive',HERE/'query3_M32_v502_cache/prepare.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    original=HERE/'prepare_global_M32_W8_v628.py';source=original.read_text()
    begin=source.index('    decision=');end=source.index('    limits=',begin)
    decision="""    decision=('The independently closed M32control compile uses98304bytes shared/block on both actual targets, '
        'whose retained profile properties report102400bytes/SM and101376bytes/block. Eight-warps is slower, '
        'and M16/K16 is already rejected. Test one distinct M32/K32/full512/four-warp/one-stage host binding '
        'against unchanged four-warp/three-stage control. Shallower software pipelining may reduce shared '
        'storage or register live ranges but can lose load overlap. First measure the actual compiled '
        'resource change; no linear shared-memory-to-residency or MFU forecast. Entire native kernel, '
        'represented BF16 inputs and FP32 MMA remain unchanged.')
"""
    begin_controls=source.index("    write(PREP/'CPU_controls.json'")
    end_controls=source.index('    sources=',begin_controls)
    controls="""    write(PREP/'CPU_controls.json',dict(passed=True,source_derivation_only=True,
        entire_native_kernel_AST_unchanged=True,exact_source_inverse=True,source_drift_rejected=True,
        GPU_initialized=False,compiler_suite='test_inference_adk_qat_global_s1_compile',
        regression_execution_pending=True,regressions_required_before_compiler_Docker=True,
        expected_regression_cases=9,scope='CPU-only source checks here; the queued compiler entry '
            'must execute the candidate admission regressions successfully before Docker launch.'))
"""
    begin_research=source.index("    write(PREP/'research_sources.json'")
    end_research=source.index("    write(PREP/'CPU_controls.json'",begin_research)
    research="""    write(PREP/'research_sources.json',dict(
        sources=['https://triton-lang.org/main/python-api/generated/triton.Config.html',
                 'https://triton-lang.org/main/python-api/generated/triton.language.range.html'],
        observed='Triton documents num_stages as software pipeline depth. Kernel launch num_stages '
            'pipelines dot-feeding loads, unlike the broader tl.range attribute. The frozen kernel '
            'contains no explicit num_stages loop override. Current M32control actual compile uses '
            '98304bytes shared/block; retained current-device properties report102400bytes shared/SM.',
        inference='One-stage M32/K32 keeps logical tiling and arithmetic fixed while testing reduced '
            'pipeline buffering. Compiled storage, numerical checks and actual timing must decide; '
            'neither occupancy nor performance follows from this source-level change.'))
"""
    generated=HERE/'prepare_global_M32_S1_generated_v678.py'
    proof=helper.derive(original,generated,[
        (source[begin:end],decision),(source[begin_controls:end_controls],controls),
        (source[begin_research:end_research],research),
        ('global_attention_M32_W8_v628','global_attention_M32_S1_v678'),
        ("('launch_num_warps',8,ast.AnnAssign),('launch_num_stages',3,ast.AnnAssign)",
         "('launch_num_warps',4,ast.AnnAssign),('launch_num_stages',1,ast.AnnAssign)"),
        ('warps=8,stages=3','warps=4,stages=1'),
        ('M32-eight-warps','M32-one-stage'),('M32/eight-warp','M32/one-stage'),
        ('global_w8_compile','global_s1_compile'),('global_M32_W8_compile_v628','global_M32_S1_compile_v678'),
        ('global-M32-W8-compile-CPU-20261020-v628','global-M32-S1-compile-CPU-20261020-v678')])
    runpy.run_path(str(generated),run_name='__main__')
    helper.write(PREP/'preparation_derivation_v678.json',dict(passed=True,derivation=proof,
        regressions_must_precede_compilation=True,CPU_enqueued=False,GPU_enqueued=False))
