"""Default-off R32 CPU/GPU accumulation operation; frozen scaffold is privately forked."""
import argparse
import hashlib
import importlib.util
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-attention-native-order-replicas-GPU-accum-resume-20261010-"
PREP = HERE / (PREFIX + "preparation-v1.json")
AP = HERE / (PREFIX + "admitted-plan-v1.json")
CANDIDATE = HERE / (PREFIX + "candidate-v1.py")
ORIGINAL_WORKER = HERE / "sft31-current-attention-native-order-replicas-resume-20261010-worker-v1.py"
ORIGINAL_CANDIDATE = HERE / "sft31-current-attention-native-order-replicas-resume-20261010-candidate-v1.py"
SCAFFOLD = HERE / "sft31-current-attention-head-parallelism-resume-20261010-v1.py"
for path, digest in ((ORIGINAL_WORKER, "81aaf4f22626c83bce41c5814ad267a632f14d9600a5183a3a58dedfd89058cd"),
                     (SCAFFOLD, "cb8f239d3a59df35e806eeaafa2fc14195e7958106b5320742839aabd9bad185")):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Frozen stdlib scaffold drift: " + str(path))
spec = importlib.util.spec_from_file_location("owned_frozen_R_worker", ORIGINAL_WORKER)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
scaffold = original.scaffold
scaffold.PREP, scaffold.AP = PREP, AP

# Only arm selection/report labels differ in this private operation scaffold.
ADMISSION_SEAMS = [
    ("plan['head_chunks'] == [4, 32]", "plan['head_chunks'] == [32] and plan['operation_variants'] == ['cpu', 'gpu']"),
    ("Bounded native4/private32 screen", "Bounded R32 CPU/GPU accumulation screen"),
]
RUN_SEAMS = [
    ("plan = admission(path)", "plan = admission(path, output)"),
    ("for heads in plan['head_chunks']:", "for accumulator in plan['operation_variants']:"),
    ("private_backend(native, heads)", "private_backend(native, accumulator)"),
    ("mode='control' if heads == 4 else 'candidate'", "mode='control' if accumulator == 'cpu' else 'candidate'"),
    ("kind + '-heads' + str(heads) + '-trace.json'", "kind + '-' + accumulator + '-trace.json'"),
    ("dict(head_chunk=heads, unprofiled_host_seconds_diagnostic=unprofiled_seconds,", "dict(head_chunk=32, accumulator_device=accumulator, unprofiled_host_seconds_diagnostic=unprofiled_seconds,"),
    ("strict4_pair_diagnostic=base.errors", "CPU_accumulator_pair_diagnostic=base.errors"),
    ("SHA256=base.represented_digest(results[name], torch))", "SHA256=base.represented_digest(results[name], torch),\n                        repeat_SHA256=base.represented_digest(first[name], torch),\n                        CPU_accumulator_SHA256=base.represented_digest((results if control is None else control)[name], torch))\n                    metric = entry['metrics'][name]\n                    metric['exact_repeat'] = metric['SHA256'] == metric['repeat_SHA256']\n                    metric['exact_CPU_accumulator'] = metric['SHA256'] == metric['CPU_accumulator_SHA256']"),
    ("if heads == 4:", "if accumulator == 'cpu':"),
    ("ACTUAL_SM89_STRICT_HEAD_PARALLELISM_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD", "ACTUAL_SM89_R32_GPU_ACCUMULATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD"),
    ("scope='Unchanged native forward; private backward32 changes head grouping and repeated-KV chunk limits. '\n                  'Strict4 pairs use old residency tolerance only as diagnostics; this arithmetic change needs fresh qualification. '\n                  'One unprofiled then profiled operation per variant, not ABBA or whole-training performance. '\n                  'Retained independent FP32 reference uncertainty and prior absolute/zero failures remain held.'", "scope='Both arms use earned R32 backward and unchanged native forward. GPU arm preserves reverse FP32 add order; '\n                  'completed accumulators stage to CPU once before original final CPU casts/return. '\n                  'CPU-versus-GPU arithmetic and old absolute/zero-row failures remain held. '\n                  'One unprofiled then profiled operation per arm/case; not ABBA or whole-training performance.'"),
    ("output / 'head-screen.json'", "output / 'GPU-accum-screen.json'"),
]
SOURCE_INVERSES = {}
for function, seams in ((scaffold.admission, ADMISSION_SEAMS), (scaffold.run, RUN_SEAMS)):
    before = inspect.getsource(function)
    after = before
    for left, right in seams:
        scaffold.require(after.count(left) == 1, "One private scaffold seam: " + left)
        after = after.replace(left, right, 1)
    inverse = after
    for left, right in reversed(seams):
        scaffold.require(inverse.count(right) == 1, "One private inverse seam")
        inverse = inverse.replace(right, left, 1)
    scaffold.require(inverse == before, "Complete frozen scaffold inverse")
    SOURCE_INVERSES[function.__name__] = dict(before_sha256=hashlib.sha256(before.encode()).hexdigest(),
        after_sha256=hashlib.sha256(after.encode()).hexdigest(), exact_whole_inverse=True, seams=len(seams))
    exec(compile(after, '<private_R32_GPU_accumulation_operation_' + function.__name__ + '>', 'exec'), vars(scaffold))

backends = {}

def owned_backend(native, accumulator):
    scaffold.require(accumulator in ('cpu', 'gpu'), 'Prepared accumulator device only')
    if accumulator not in backends:
        source = ORIGINAL_CANDIDATE if accumulator == 'cpu' else CANDIDATE
        backends[accumulator] = original.original_load(source, 'owned_R32_' + accumulator + '_accumulation')
    backend = backends[accumulator].create(native, 32)
    backend._accumulator_device = accumulator
    return backend


def owned_load(path, name):
    module = original.owned_load(path, name)
    if name != 'owned_head_strict_helper':
        return module
    old_scope = module.Scope
    class Scope(old_scope):
        def __init__(self, backend, torch, rank, mode):
            super().__init__(backend, torch, rank, mode)
            key = 'candidate_body_CPU_accumulation_cast_return_and_tensor_operations_unchanged_by_flag_seam'
            self.source_inverse['candidate_body_accumulation_cast_return_and_tensor_operations_unchanged_by_flag_seam'] = self.source_inverse.pop(key)
            self.source_inverse.update(accumulator_device=backend._accumulator_device,
                complete_accumulators_staged_to_CPU_before_original_final_casts=True)
        def finish(self, completed):
            receipt = super().finish(completed)
            receipt['regions_restored_before_accumulation'] = receipt.pop('regions_restored_before_CPU_accumulation')
            receipt['scope'] = 'Strict nested attention gradient only, then original False5 before each arm accumulation; final CPU casts retained. No qualification.'
            return receipt
    return SimpleNamespace(**{**vars(module), 'Scope': Scope})

scaffold.private_backend, scaffold.load = owned_backend, owned_load
inherited_admission = scaffold.admission


def queue_contract(plan, path, output, job):
    output = output.resolve()
    expected_output = HERE.parents[2] / 'benchmarks/results/training_perf/gpu_queue/jobs' / plan['job_label'] / 'worker'
    scaffold.require(output == expected_output, 'Exact queue-owned worker output')
    expected_command = [str(output) if value == '{output}' else value for value in plan['root_command']]
    actual_command = [str(output) if value == '{output}' else value for value in job['command']]
    expected_sources = {**plan['source_sha256'], str(PREP): scaffold.sha(PREP), str(path): scaffold.sha(path)}
    scaffold.require(job['label'] == plan['job_label'] and job['kind'] == 'diagnostic'
        and job['diagnostic_timing'] is True and job['gpus'] == [3]
        and job['cpu_threads'] == job['worker_threads'] == 1 and job['max_ram_gib'] == 4
        and job['timeout_seconds'] == 120 and job['max_gpu_memory_mib'] == {'3': 4096}
        and job['max_artifact_bytes'] == 64 * 2**20 and actual_command == expected_command
        and job['source_sha256'] == expected_sources, 'Exact prepared/runtime queue contract and source registry')
    return expected_command


def admission(path, output, *, prepared_job=None):
    plan = inherited_admission(path)
    job = prepared_job if prepared_job is not None else json.loads((output.parent / 'job.json').read_text())
    command = queue_contract(plan, path, output, job)
    if prepared_job is None:
        scaffold.require(sys.argv == command[1:], 'Actual runtime argv/output')
    else:
        scaffold.require(not output.parent.exists(), 'Prepared contract only; no pre-created queued job')
    return plan


scaffold.admission = admission
run = scaffold.run

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_GPU_calls":0}')
    else:
        scaffold.require(args.plan and args.output, 'Root R32 GPU-accumulation command')
        run(args.plan, args.output)
