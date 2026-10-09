"""Source/metadata-only CPU45 preparation of the retained C1 partial reader."""
import ast
import copy
from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time

from e2b_grpo_query_tile_capacity_resume_20261009_v1 import HERE, ROOT, POLICY, read, require, sha, write
from e2b_grpo_query_tile_capacity_resume_20261009_partial_readout_v2 import FAILURE, MISSING, protected

STEM = 'e2b_grpo_query_tile_capacity_resume_20261009'
READER = HERE / (STEM + '_partial_readout_v2.py')
PREP = HERE / (STEM + '_partial_preparation_v2.json')
PROOF = HERE / (STEM + '_partial_source_proof_v2.json')
MF = HERE / (STEM + '_partial_CPU_manifest_preparation_v2.json')


def link(path):
    path = Path(path)
    require(path.suffix in ('.py', '.json') and path.stat().st_size <= 8 * 2**20, 'Small source/metadata only')
    return dict(path=str(path), sha256=sha(path))


def function(path, name):
    text = Path(path).read_text()
    node = next(node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == name)
    return node, ast.get_source_segment(text, node)


def main():
    started = time.monotonic()
    require(os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
            and all(os.environ.get(key) == '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
            'CPU45/math1/empty CUDA required')
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Partial-reader prep100s')))
    signal.setitimer(signal.ITIMER_REAL, 100)
    ap, gpu_mf = [HERE / (STEM + suffix) for suffix in ('_admitted_plan_v1.json', '_manifest_admitted_v1.json')]
    gp, manifest = read(ap), read(gpu_mf)
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / manifest['label']
    receipt_path, runtime_path = job / 'receipt.json', job / 'worker/retained-query128-result.json'
    receipt, runtime = read(receipt_path), read(runtime_path)
    require(receipt['exit_code'] == 1 and receipt['reason'] == 'completed' and runtime['completed'] is False
            and runtime['error'] == FAILURE and runtime['timings'] == [] and not runtime['timing_dispatched']
            and len(runtime['retained_arrays']) == 8, 'Exact retained late-source failure required')
    require(str(MISSING) not in manifest['source_sha256'] and all(sha(path) == digest for path, digest in manifest['source_sha256'].items()),
            'Preserved original 35 source pins and known omitted helper required')
    data_files = [*gp['full_references'].values(), *runtime['retained_arrays']]
    require(all(Path(row['path']).stat().st_size == row['bytes'] for row in data_files), 'Retained data extents changed')
    full_path = HERE / 'e2b_global_triangular_qk_native_backward_operation_resume_20261008_v1.py'
    numerics = HERE / 'e2b_global_triangular_qk_numerics_resume_20261008_v1.py'
    summary = HERE / 'e2b_query_tiled_attention_readout_resume_20261008.py'
    metric_path = HERE / 'e2b_gelu_product_backward_readout_resume_20261008.py'
    full_node, full_source = function(full_path, 'full_metric')
    summary_node, summary_source = function(summary, 'summarize')
    metric_node, metric_source = function(metric_path, 'metric')
    rounding_node, rounding_source = function(MISSING, 'rounding')
    edges = []
    for path, node, expected in ((full_path, full_node, 'e2b_global_triangular_qk_numerics_resume_20261008_v1'),
                                 (summary, summary_node, 'sft31_attention_tail_audit_v1'),
                                 (metric_path, metric_node, 'sft31_sdpa_fp64_reference_v1')):
        require(any(isinstance(child, ast.ImportFrom) and child.module == expected for child in ast.walk(node)),
                'Actual nested numerical import edge changed')
        edges.append(dict(path=str(path), function=node.name, lazy_project_import=expected))
    require("source()[0]" in full_source and "ast.FunctionDef) and n.name=='metric'" in summary_source
            and 'from sft31_sdpa_fp64_reference_v1 import rounding' in metric_source
            and not any(isinstance(node, ast.MatMult) for node in ast.walk(rounding_node)),
            'Dynamically extracted original summary/metric and rounding-only helper closure required')
    require('POLICY' in metric_source and "'BF16_ULP_multiplier':1.5" in summary_source
            and "'global_RMS_allowance':1e-6" in summary_source and "'row_RMSE_multiplier':.0045" in summary_source,
            'Original metric budgets remain frozen')
    graph = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/torch/autograd/graph.py'
    graph_source = graph.read_text()
    require('To avoid reference cycle, the return value of ``pack_hook`` cannot hold a' in graph_source
            and 'reference to the input tensor. For example, use `lambda x: x.detach()`' in graph_source,
            'Installed saved-hook contract required')
    source = READER.read_text()
    ast.parse(source)
    require(source.index("protected(read(plan['preparation']), plan)") < source.index('import numpy as np')
            and 'torch' not in {node.names[0].name for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Import)}
            and 'np.matmul' not in source and '.double()' not in source, 'CPU admission must precede payload/framework numerical work; zero new GEMMs')
    prep = dict(schema='e2b_specific_C1_retained_query128_partial_CPU_preparation_v2', default_off=True, dispatch_allowed=False,
                hold_reason='Explicit root CPU source admission required; this audits retained failure outputs, never re-dispatches GPU training.',
                preparation=str(PREP), reader=str(READER), reader_sha256=sha(READER), numerical_policy=POLICY,
                resource=dict(CPU=1, math=1, RAM_GiB=2, worker_seconds=100, queue_seconds=110),
                GPU_operation=dict(job=str(job), admitted_plan=link(ap), manifest=link(gpu_mf),
                                   receipt=link(receipt_path), result=link(runtime_path)),
                data_files=data_files, missing_original_GPU_source_pin=str(MISSING),
                missing_GPU_helper_hash_unknown=True, scope=gp['represented_scope'],
                decision='Reproduce all8 original frozen-policy output/reference metrics from the specific failed GPU receipt; compare native/candidate and classify small-output outliers without relaxing gates. Preserve failed source tier and distinct persistent-memory baselines. No GPU/new FP64 GEMMs.',
                classifications=dict(small_output_proxy_abs_below_row_RMS_fraction=.01,
                                     underlying_dot_product_cancellation='unknown without absolute-sum conditioning/intermediates',
                                     classifications_do_not_change_qualification=True),
                automatic_promotion=False, new_FP64_GEMMs=0, re_GPU_dispatch=False, source_sha256={})
    positive = copy.deepcopy(prep)
    positive.update(default_off=False, dispatch_allowed=True, hold_reason=None,
                    root_source_admission=dict(path='/tmp/root-partial-review.json', sha256='1' * 64),
                    source_sha256={'/tmp/root-partial-review.json': '1' * 64})
    protected(prep, positive)
    rejected = []
    for field in ('default_off', 'dispatch_allowed', 'hold_reason', 'GPU_operation', 'data_files', 'numerical_policy',
                  'resource', 'classifications', 'missing_GPU_helper_hash_unknown', 'root_source_admission', 'source_sha256'):
        bad = copy.deepcopy(positive)
        bad[field] = 'mutated'
        try:
            protected(prep, bad)
        except (ValueError, TypeError, KeyError):
            rejected.append(field)
        else:
            raise ValueError('Changed partial admission accepted: ' + field)
    actual = subprocess.run([sys.executable, str(READER)], text=True, capture_output=True, check=True, timeout=10)
    require(read_json(actual.stdout) == dict(dispatch_allowed=False, GPU_framework_calls=0), 'Actual default-off CLI changed')
    with tempfile.TemporaryDirectory(prefix=STEM + '_partial_CPU_', dir=HERE) as directory:
        held = Path(directory) / 'held.json'
        write(held, dict(preparation=str(held), default_off=True, dispatch_allowed=False, hold_reason='held'))
        actual_held = subprocess.run([sys.executable, str(READER), '--run', '--plan', str(held), '--output', str(Path(directory) / 'forbidden')],
                                     text=True, capture_output=True, timeout=10)
        require(actual_held.returncode != 0 and 'Exact root CPU admission required before retained payloads' in actual_held.stderr
                and not (Path(directory) / 'forbidden').exists(), 'Actual held partial reader must reject before payloads/output')
    require(not any(name in sys.modules for name in ('numpy', 'torch', 'triton', 'safetensors')), 'Preparation imported framework')
    proof = dict(status='SPECIFIC_C1_PARTIAL_CPU_READER_SOURCE_READY_PENDING_ROOT_ADMISSION', created_utc=datetime.now(timezone.utc).isoformat(),
                 reader_sha256=sha(READER), frozen_GPU_v1_preserved=True, original_GPU_failure=FAILURE,
                 original_strict_coordinate_counts={arm: {name: row['coordinate_failures'] for name, row in entries.items()}
                                                    for arm, entries in runtime['metrics'].items()},
                 lazy_metric_AST_import_edges=edges, dynamically_extracted_summary_and_metric_checked=True,
                 complete_executed_metric_lazy_project_closure=[str(path) for path in
                     (full_path, numerics, summary, metric_path, HERE / 'sft31_attention_tail_audit_v1.py', MISSING)],
                 added_late_CPU_metric_helper=link(MISSING), original_GPU_helper_source_hash_unknown=True,
                 no_new_FP64_reference_GEMMs=True, reference_and_output_stat_bytes=sum(row['bytes'] for row in data_files),
                 payload_reads=0, archive_hashes=0, framework_imports=0, GPU_calls=0,
                 rejected_admission_mutations=rejected, actual_default_off=read_json(actual.stdout), actual_held_rejection=True,
                 persistent_delta_bytes=runtime['memory']['candidate']['persistent_inputs_bytes'] - runtime['memory']['current_native']['persistent_inputs_bytes'],
                 persistent_delta_cause='unknown; exactly64MiB is compatible with lazy workspace but does not prove it',
                 pack_hook_contract_source=link(graph), pack_hook_reference_cycle_hazard_source_supported=True,
                 observed_memory_delta_caused_by_pack_reference_cycle='unknown',
                 numerical_or_memory_or_quality_promotion=False,
                 CPU=dict(affinity=[45], math_threads=1, seconds=time.monotonic() - started,
                          peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024))
    write(PROOF, proof)
    sources = dict(manifest['source_sha256'])
    for path in (READER, Path(__file__), PROOF, MISSING, graph, gpu_mf, receipt_path, runtime_path, job / 'launch.json',
                 job / 'job.json', job / 'worker/executed-plan.json'):
        row = link(path)
        sources[row['path']] = row['sha256']
    prep['source_sha256'] = sources
    write(PREP, prep)
    mf = dict(label=STEM + '_partial_independent_CPU_v2', kind='cpu', diagnostic_timing=True,
              default_off=True, dispatch_allowed=False, hold_reason=prep['hold_reason'], automatic_promotion=False,
              decision=prep['decision'], gpus=[], cpu_threads=1, worker_threads=1, max_ram_gib=2,
              timeout_seconds=110, max_gpu_memory_mib={}, environment={},
              command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(READER), '--run', '--plan',
                       str(HERE / (STEM + '_partial_CPU_admitted_plan_v2.json')), '--output', '{output}'],
              source_sha256={**sources, str(PREP): sha(PREP)})
    spec = importlib.util.spec_from_file_location('_partial_query128_queue_validate', HERE.parent / 'gpu_queue.py')
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    queue.validate(mf, verify_sources=True)
    write(MF, mf)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(readable_result(PREP, PROOF, MF, len(sources), started))


def read_json(value):
    import json
    return json.loads(value)


def readable_result(prep, proof, manifest, pins, started):
    import json
    return json.dumps(dict(status='READY_HELD_SPECIFIC_C1_PARTIAL_CPU_READOUT', preparation=link(prep), proof=link(proof),
                           manifest=link(manifest), pins=pins, CPU_seconds=time.monotonic() - started))


if __name__ == '__main__':
    main()
