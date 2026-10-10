"""Default-off global512 stock split-key operation screen on one admitted card."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-attention-keysplit-resume-20261010-'
CANDIDATE = HERE / (PREFIX + 'candidate-v1.py')
RESIDENT = HERE / 'sft31-current-GPU-resident-backward-resume-20261010-candidate-v1.py'
PRIOR_WORKER = HERE / 'sft31-current-GPU-resident-backward-resume-20261010-worker-v1.py'
HEAD = HERE / 'sft31-current-attention-head-parallelism-resume-20261010-v1.py'
PREPS = {i: HERE / (PREFIX + f'preparation-gpu{i}-v2.json') for i in (3, 0)}
APS = {i: HERE / (PREFIX + f'admitted-plan-gpu{i}-v2.json') for i in (3, 0)}


def require(value, message):
    if not value: raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''): digest.update(block)
    return digest.hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def queue_contract(plan, path, output, job):
    card = plan['GPU']['index']
    expected_output = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / plan['job_label'] / 'worker'
    require(output.resolve() == expected_output, 'Exact queue-owned output')
    command = [str(output) if item == '{output}' else item for item in plan['root_command']]
    actual = [str(output) if item == '{output}' else item for item in job['command']]
    sources = {**plan['source_sha256'], str(PREPS[card]): sha(PREPS[card]), str(path): sha(path)}
    require(job['label'] == plan['job_label'] and job['kind'] == 'diagnostic'
            and job['diagnostic_timing'] is True and job['gpus'] == [card]
            and job['cpu_threads'] == job['worker_threads'] == 1 and job['max_ram_gib'] == 4
            and job['timeout_seconds'] == 75 and job['max_gpu_memory_mib'] == {str(card): 4096}
            and job['max_artifact_bytes'] == 64 * 2**20 and actual == command
            and job['source_sha256'] == sources and job['decision'] == plan['decision'],
            'Exact source/command/decision/resource queue contract')
    return command


def admission(path, output, *, prepared_job=None):
    plan = json.loads(path.read_text()); card = plan['GPU']['index']
    require(card in APS and path.resolve() == APS[card], 'Exact card-specific AP')
    prep = json.loads(PREPS[card].read_text())
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and set(plan) == set(prep) | {'root_source_admission'}
            and all(plan[key] == value for key, value in prep.items()
                    if key not in ('default_off', 'dispatch_allowed')), 'Protected preparation')
    for source, digest in plan['source_sha256'].items(): require(sha(source) == digest, 'Pinned source: ' + source)
    # Root preflight separately declares these raw-file hashes; no values parsed.
    for item in plan['retained_references'].values():
        require(Path(item['path']).stat().st_size == item['bytes'] and sha(item['path']) == item['sha256'], 'Retained reference integrity')
    review = plan['root_source_admission']
    require(sha(review['path']) == review['sha256'] and json.loads(Path(review['path']).read_text())['source_review_passed'], 'Actual root source/cost review')
    provenance = json.loads(Path(plan['capture_provenance']['path']).read_text())
    require(provenance['capture_provenance_passed'] and provenance['root_capture_review_eligible'], 'Earned actual capture provenance')
    producer = json.loads(Path(plan['retained_reference_producer']['path']).read_text())
    require(producer['owned_allocator_cleanup_pass'] and producer['numerical_qualified'] is False, 'Retained producer qualification held')
    require(next(row['reference'] for row in producer['cases'] if row['kind'] == 'global') == plan['retained_references']['global'], 'Exact reference producer')
    original = json.loads(Path(plan['original_reference_AP']['path']).read_text())
    require(original['capture_join']['metadata']['global'] == plan['metadata']['global']
            and original['numerical_policy'] == plan['numerical_policy'], 'Same represented inputs/incoming gradient/reference math')
    require(plan['key_splits'] == [1, 2, 4, 8] and plan['full_operations'] == 8
            and plan['head_chunks'] == [32] and plan['metadata'].keys() == {'global'}, 'Eight global-only operations')
    job = prepared_job if prepared_job is not None else json.loads((output.parent / 'job.json').read_text())
    command = queue_contract(plan, path, output, job)
    if prepared_job is None: require(sys.argv == command[1:], 'Actual argv')
    else: require(not output.parent.exists(), 'Prepared contract before queue directory creation')
    return plan


def backend(native, splits):
    torch = native.torch
    resident = load(RESIDENT, 'owned_current_resident').create(native, 32)
    if splits == 1:
        resident._keysplit_stats = dict(requested_key_splits=1, native_strict_control=True)
        result = resident
    else:
        result = load(CANDIDATE, 'owned_stock_keysplit').create(resident, splits, torch)
    result._accumulator_device = result._gradient_return_stage = 'gpu'
    return result


def verify_progress(backend, splits, scope, operations, query_regions, torch, flags):
    require(operations in (1, 2) and query_regions == 2, 'Declared complete operations/query regions')
    expected = operations * query_regions
    require(expected > 0 and scope.counts == dict(warmup=query_regions,
            productive=0 if operations == 1 else query_regions)
            and scope.region_returns == expected and scope.backward_calls == operations
            and scope.backward_returns == operations and scope.secondary_errors == []
            and not scope.active and flags(torch) == [False] * 5,
            'Actual strict regions, complete returns and original False5 after every operation')
    ledger = backend._keysplit_stats
    require(ledger['requested_key_splits'] == splits, 'Actual selected split arm')
    if splits == 1:
        require(ledger.get('native_strict_control') is True, 'Native strict control binding')
    else:
        require(all(ledger.get(key) == expected for key in ('common_forward_calls',
                'backward_calls', 'deterministic_flags_restored'))
                and ledger.get('secondary_errors') == [],
                'Split custom forward/backward/restore actually ran in every query region')


# Fork only the retained operation runner. No framework is imported here.
require(sha(PRIOR_WORKER) == 'c392305ca9e3f0648d7504b8c4ffb0ac2e71b2f81e350ca1be589e5cd074d1fe', 'Frozen resident worker')
require(sha(HEAD) == 'cb8f239d3a59df35e806eeaafa2fc14195e7958106b5320742839aabd9bad185', 'Frozen runner scaffold')
prior = load(PRIOR_WORKER, 'held_keysplit_resident_helpers')
original = HEAD.read_text()
node = next(n for n in ast.parse(original).body if isinstance(n, ast.FunctionDef) and n.name == 'run')
original_run = ''.join(original.splitlines(keepends=True)[node.lineno-1:node.end_lineno])
RUN_SEAMS = [
    ("90", "60"),
    ("plan = admission(path)", "plan = admission(path, output)"),
    ("backend = private_backend(native, heads)",
     "backend = private_backend(native, heads)\n                query_regions = (meta['tensors']['Q']['shape'][2] + backend.QUERY_CHUNK - 1) // backend.QUERY_CHUNK\n                require(query_regions == 2 and backend.QUERY_CHUNK == 1024, 'Actual retained two query regions')"),
    ("first, unprofiled_seconds = base.implementation(torch, backend, fixture, meta)",
     "first, unprofiled_seconds = base.implementation(torch, backend, fixture, meta)\n                verify_progress(backend, splits, scope, 1, query_regions, torch, strict.flags)"),
    ("results, profiled_seconds = phase_impl(torch, backend, fixture, meta)",
     "results, profiled_seconds = phase_impl(torch, backend, fixture, meta)\n                verify_progress(backend, splits, scope, 2, query_regions, torch, strict.flags)"),
    ("inherited_leases((3,))", "inherited_leases((plan['GPU']['index'],))"),
    ("[props.major, props.minor] == [8, 9]", "[props.major, props.minor] == plan['GPU']['capability']"),
    ("for heads in plan['head_chunks']:", "for splits in plan['key_splits']:"),
    ("private_backend(native, heads)", "private_backend(native, splits)"),
    ("rank=3, mode='control' if heads == 4 else 'candidate'", "rank=plan['GPU']['index'], mode='control' if splits == 1 else 'candidate'"),
    ("kind + '-heads' + str(heads) + '-trace.json'", "kind + '-split' + str(splits) + '-trace.json'"),
    ("dict(head_chunk=heads, unprofiled_host_seconds_diagnostic=unprofiled_seconds,", "dict(head_chunk=32, requested_num_splits_key=splits, keysplit_ledger=dict(backend._keysplit_stats), unprofiled_host_seconds_diagnostic=unprofiled_seconds,"),
    ("strict4_pair_diagnostic=base.errors", "strict_split1_pair_diagnostic=base.errors"),
    ("if heads == 4:", "if splits == 1:"),
    ("ACTUAL_SM89_STRICT_HEAD_PARALLELISM_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD", "ACTUAL_GLOBAL512_STOCK_KEYSPLIT_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD"),
    ("output / 'head-screen.json'", "output / 'keysplit-screen.json'"),
    ("scope='Unchanged native forward; private backward32 changes head grouping and repeated-KV chunk limits. '\n                  'Strict4 pairs use old residency tolerance only as diagnostics; this arithmetic change needs fresh qualification. '\n                  'One unprofiled then profiled operation per variant, not ABBA or whole-training performance. '\n                  'Retained independent FP32 reference uncertainty and prior absolute/zero failures remain held.'",
     "scope='Global D512 only; local production padding/layout is unscreened. Native strict c98 split1 control versus stock split2/4/8; '\n                  'unchanged native outer forward/reverse KV additions, candidate dense mask/native forward state. '\n                  'First operation includes first-use setup; second profiles diagnostic timing, not ABBA or training MFU. '\n                  'Stock reduction ordering and reference uncertainty remain unqualified; all numerical/quality/speed holds retained.'"),
]
rendered_run = original_run
for before, after in RUN_SEAMS:
    count = rendered_run.count(before)
    require(count == (3 if before == '90' else 1), 'Exact runner seam: ' + before)
    rendered_run = rendered_run.replace(before, after)
inverse = rendered_run
for before, after in reversed(RUN_SEAMS):
    require(inverse.count(after) == (3 if before == '90' else 1), 'Exact inverse runner seam')
    inverse = inverse.replace(after, before)
require(inverse == original_run, 'Whole retained runner inverse')
namespace = {**vars(prior.scaffold), 'HERE': HERE, 'ROOT': ROOT,
             'admission': admission, 'private_backend': backend, 'load': prior.owned_load,
             'verify_progress': verify_progress}
exec(compile(rendered_run, str(Path(__file__)) + ':private_runner', 'exec'), namespace)
run = namespace['run']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run: print('{"default_off":true,"framework_GPU_calls":0}')
    else:
        require(args.plan and args.output, 'Admitted operation arguments')
        run(args.plan, args.output)
