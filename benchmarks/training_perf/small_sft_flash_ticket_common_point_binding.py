"""Common-weight diagnostic using bounded ordered local attention backward."""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path

import small_sft_host_cache_common_point_binding as parent
import small_sft_host_cache_control as staging


configure_sft = parent.configure_sft
_library = None


def configure(build):
    global _library
    assert _library is None
    receipt = json.loads((Path(build)/'result.json').read_text())
    path = Path(receipt['library'])
    assert receipt['passed'] and hashlib.sha256(path.read_bytes()).hexdigest() == receipt['library_sha256']
    spec = importlib.util.spec_from_file_location('small_sft_flash_ticket_ext', path)
    _library = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_library)


class TicketMode(staging.LocalDeterministic):
    def __init__(self, torch, stats, library, pending):
        super().__init__(torch, stats)
        self.library, self.pending = library, pending

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        if op is not self.operation:
            return op(*args, **(kwargs or {}))
        assert not self.torch.are_deterministic_algorithms_enabled()
        assert len(args) == 14 and args[6] is args[7] is None
        length = args[1].shape[1]
        assert args[8:12] == (length, length, 0., True)
        assert kwargs == dict(scale=1., window_size_left=511, window_size_right=0)
        gradients = self.library.backward(*args[:6])
        assert len(gradients) == 4
        self.pending.append((length, gradients[3]))
        self.stats['deterministic_local_backwards'] += 1
        return gradients[:3]


def validate(pending, residents):
    rows = [dict(tokens=length, next_job=status[0], failure=status[1],
                 expected_next_job=8*((length+31)//32)+residents)
            for length, tensor in pending for status in [tensor.cpu().tolist()]]
    passed = bool(rows) and all(row['failure'] == 0 and
        row['next_job'] == row['expected_next_job'] for row in rows)
    return rows, passed


@contextmanager
def binding(torch, gemma, **kwargs):
    assert _library is not None
    old_mode = staging.LocalDeterministic
    pending = []
    factory = lambda torch, stats: TicketMode(torch, stats, _library, pending)
    staging.LocalDeterministic = factory
    active = None
    try:
        with parent.binding(torch, gemma, **kwargs) as state:
            active = parent.shadow._active
            yield state
    finally:
        assert staging.LocalDeterministic is factory
        staging.LocalDeterministic = old_mode
        if active is not None:
            residents = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
            rows, passed = validate(pending, residents)
            path = active.output/f'rank{active.rank}.host-cache-control.json'
            report = json.loads(path.read_text()) if path.exists() else dict(complete=False)
            report.update(local_backward_provider='native_arithmetic_ordered_ticket_v3',
                          strict_Torch_determinism=False, ticket_calls=len(rows),
                          ticket_statuses=rows, all_ticket_statuses_passed=passed,
                          ticket_mode_restored=True)
            report['scope'] = report.get('scope', '').replace(
                'original native strict deterministic local backward only.',
                'native local arithmetic with bounded ordered dQ ticket publication; strict Torch mode disabled.')
            if not passed:
                report['complete'] = False
            path.write_text(json.dumps(report, indent=2)+'\n')
            assert passed and len(rows) == 196, 'Incomplete or failed ordered local backward'


# The recipe loader executes provider files under private names. Export the one
# configured owner, as the existing common-point provider shim does.
if __name__ != 'small_sft_flash_ticket_common_point_binding':
    from small_sft_flash_ticket_common_point_binding import binding, configure, configure_sft
