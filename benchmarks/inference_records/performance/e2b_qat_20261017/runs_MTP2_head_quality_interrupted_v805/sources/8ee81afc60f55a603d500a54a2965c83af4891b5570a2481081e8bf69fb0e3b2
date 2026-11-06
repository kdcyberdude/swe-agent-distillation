"""Execute native KV admission control with symbolic block counts, without Torch."""
import ast
import __future__
from enum import Enum
import hashlib
import json
from pathlib import Path
import resource
import signal
from types import SimpleNamespace as NS

BASE = Path(__file__).resolve().parent
PREP = BASE / 'native_admission_v502_cache'
NATIVE = BASE / 'native_KV_pool_v555'
RequestStatus = Enum('RequestStatus', ['WAITING', 'PREEMPTED', 'RUNNING'])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    signal.alarm(10)
    resource.setrlimit(resource.RLIMIT_AS, (128*2**20, 128*2**20))
    manager_source = NATIVE / 'kv_cache_manager.py'
    manager = next(node for node in ast.parse(manager_source.read_text()).body
                   if isinstance(node, ast.ClassDef) and node.name == 'KVCacheManager')
    method = next(node for node in manager.body
                  if isinstance(node, ast.FunctionDef) and node.name == 'allocate_slots')
    namespace = dict(RequestStatus=RequestStatus)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(manager_source),
                 'exec', flags=__future__.annotations.compiler_flag), namespace)
    allocate = namespace['allocate_slots']
    outcomes = []

    def case(name, status, free, watermark, *, scheduled=True, full=True,
             tokens=64, reserved=0, new=16, admitted):
        calls = []
        result = object()

        def blocks(**kwargs):
            calls.append(('count', kwargs))
            # A symbolic coordinator isolates the native admission branch.
            return (kwargs['num_tokens'] + 15) // 16

        coordinator = NS(get_num_blocks_to_allocate=blocks,
            remove_skipped_blocks=lambda *a, **k: calls.append(('remove', k)),
            allocate_new_blocks=lambda *a: (calls.append(('allocate', a)), (7,))[1],
            cache_blocks=lambda *a: calls.append(('cache', a)))
        state = NS(max_model_len=32768, watermark_blocks=watermark,
            empty_kv_cache_blocks=NS(blocks=()),
            block_pool=NS(get_num_free_blocks=lambda: free), coordinator=coordinator,
            create_kv_cache_blocks=lambda raw: result)
        request = NS(status=status, request_id='fixture', num_computed_tokens=0,
                     num_tokens=tokens, num_prompt_tokens=tokens, num_in_flight_tokens=0)
        value = allocate(state, request, new, full_sequence_must_fit=full,
                         reserved_blocks=reserved, has_scheduled_reqs=scheduled)
        assert (value is result) == admitted, name
        assert (value is None) != admitted, name
        assert any(kind == 'allocate' for kind, _ in calls) == admitted, name
        outcomes.append(dict(name=name, status=status.name, free_blocks=free,
            watermark_blocks=watermark, other_reserved_blocks=reserved,
            has_scheduled_reqs=scheduled, full_input_check=full,
            input_tokens=tokens, admitted=admitted,
            count_arguments=[args for kind, args in calls if kind == 'count']))

    case('waiting_without_headroom_rejected', RequestStatus.WAITING, 5, 2, admitted=False)
    case('preempted_without_headroom_rejected', RequestStatus.PREEMPTED, 5, 2, admitted=False)
    case('running_growth_ignores_admission_watermark', RequestStatus.RUNNING, 5, 2, admitted=True)
    case('first_request_ignores_admission_watermark', RequestStatus.WAITING, 5, 2,
         scheduled=False, admitted=True)
    case('zero_watermark_retains_original_admission', RequestStatus.WAITING, 5, 0, admitted=True)
    case('exact_required_blocks_fit', RequestStatus.WAITING, 6, 2, admitted=True)
    case('whole_input_rejects_where_chunk_would_fit', RequestStatus.WAITING, 5, 2,
         tokens=128, admitted=False)
    case('chunk_only_check_admits_same_request', RequestStatus.WAITING, 5, 2,
         tokens=128, full=False, admitted=True)
    case('other_inflight_reservation_preserved', RequestStatus.WAITING, 5, 2,
         full=False, reserved=3, admitted=False)
    # This admission still does not budget the request's future generated tokens.
    assert outcomes[5]['count_arguments'][0]['num_tokens'] == 64
    config = ast.parse((PREP/'config/scheduler.py').read_text())
    cls = next(node for node in config.body if isinstance(node, ast.ClassDef)
               and node.name == 'SchedulerConfig')
    defaults = {node.target.id: node.value for node in cls.body
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)}
    assert ast.literal_eval(defaults['scheduler_reserve_full_isl']) is True
    watermark = defaults['watermark']
    assert isinstance(watermark, ast.Call)
    assert {kw.arg: ast.literal_eval(kw.value) for kw in watermark.keywords} == dict(default=0.0, ge=0.0, lt=1.0)
    args = (PREP/'engine/arg_utils.py').read_text()
    assert 'scheduler_group.add_argument("--watermark", **scheduler_kwargs["watermark"])' in args
    assert 'watermark=self.watermark,' in args
    scheduler = (NATIVE/'scheduler.py').read_text()
    assert 'watermark=self.scheduler_config.watermark,' in scheduler
    config_path = BASE/'native_P16384_nsys5_fd_v546/prepared_sources/run-config.json'
    flags = json.loads(config_path.read_text())['vllm_extra_args']
    assert '--watermark' not in flags and '--scheduler-reserve-full-isl' not in flags
    sources = [Path(__file__), manager_source, NATIVE/'scheduler.py',
               PREP/'config/scheduler.py', PREP/'engine/arg_utils.py', config_path]
    report = dict(passed=True, symbolic_allocator_cases=outcomes,
        native_defaults=dict(scheduler_reserve_full_isl=True, watermark=0.0),
        native_watermark_CLI='--watermark',
        source_sha256={str(path): sha(path) for path in sources},
        scope='Exact native allocator control flow with symbolic coordinator/block counts. '
              'No Torch/model/GPU, actual hybrid-group block calculation, memory-safety, '
              'throughput or quality proof. Admission watermark is not a hard ceiling on '
              'running-request growth; full-input admission excludes future generated tokens. '
              'No runtime setting, actor lane, model arithmetic or acceptance gate changes.')
    with (PREP/'CPU_admission_proof.json').open('x') as stream:
        stream.write(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(passed=True, cases=len(outcomes), defaults=report['native_defaults'])))


if __name__ == '__main__':
    main()
