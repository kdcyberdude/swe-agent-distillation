"""Default-off serial group4 raw-weight lifetime protocol; no framework imports."""
from contextlib import contextmanager
import json
import time
import uuid


def require(ok, message):
    if not ok:
        raise ValueError(message)


class CohortGate:
    """All-six metadata-only gate with single-use claims and shared first abort."""
    def __init__(self, store, rank, attempt, *, timeout=30):
        require(rank in range(6) and uuid.UUID(hex=attempt).hex == attempt and 0 < timeout <= 30,
                'Exact six-rank fresh-attempt metadata gate')
        self.store, self.rank, self.prefix, self.timeout = store, rank, 'grouped32k/' + attempt, timeout
        self.serial = 0

    def __call__(self, event, error=None):
        serial = self.serial; self.serial += 1
        abort = self.prefix + '/abort'
        if error is not None:
            self.store.compare_set(abort, b'', json.dumps(dict(rank=self.rank, event=event,
                error=str(error)[:512]), sort_keys=True).encode())
        key = f'{self.prefix}/{serial}/{self.rank}'
        value = json.dumps(dict(event=event, nonce=uuid.uuid4().hex), sort_keys=True).encode()
        require(self.store.compare_set(key, b'', value) == value, 'Reused cohort gate key')
        keys = [f'{self.prefix}/{serial}/{rank}' for rank in range(6)]
        deadline = time.monotonic() + self.timeout
        while True:
            if self.store.check([abort]):
                raise RuntimeError('Cohort abort: ' + self.store.get(abort).decode())
            if self.store.check(keys):
                events = [json.loads(self.store.get(k))['event'] for k in keys]
                if all(x == event for x in events):
                    return
                self.store.compare_set(abort, b'', b'Common group visitation event mismatch')
            if time.monotonic() >= deadline:
                self.store.compare_set(abort, b'', b'Bounded group cohort gate timeout')
            time.sleep(0.002)


class Cursor:
    """A fixed per-pass visitation DAG; local VJPs introduce no collectives."""
    def __init__(self, *, groups=tuple(range(0, 60, 4)), enabled=False):
        require(enabled is True and groups in (tuple(range(0, 60, 4)), (56,)),
                'Default-off whole-model schedule or exact last-group operation')
        self.windows = tuple(('forward', g) for g in groups) + tuple(('backward', g) for g in reversed(groups))
        self.index = 0; self.window = None; self.stage = None; self.layers = []
        self.recomputed = False; self.active_vjps = 0; self.vjp_counts = {}; self.events = []
        self.failed = False

    def begin(self, phase, start):
        require(not self.failed and self.window is None and self.index < len(self.windows)
                and (phase, start) == self.windows[self.index], 'Exact common group window order')
        self.window = (phase, start); self.stage = 'forward' if phase == 'forward' else 'await_recompute'
        self.layers = []; self.recomputed = False; self.vjp_counts = {i: 0 for i in range(start, start + 4)}
        self.events.append(('window', phase, start))

    def enter_layer(self, layer):
        require(not self.failed and self.window is not None, 'Live group cursor')
        phase, start = self.window
        expected = list(range(start, start + 4)) if self.stage in ('forward', 'recompute') else list(range(start + 3, start - 1, -1))
        require(self.stage in ('forward', 'recompute', 'inner_backward')
                and len(self.layers) < 4 and layer == expected[len(self.layers)], 'Exact native layer forward/replay order')
        self.layers.append(layer); self.events.append(('layer', self.stage, layer))

    def begin_recompute(self):
        require(self.window and self.window[0] == 'backward' and self.stage == 'await_recompute',
                'One outer group recompute before inner checkpoint inputs')
        self.stage = 'recompute'; self.layers = []

    def end_recompute(self):
        require(self.stage == 'recompute' and len(self.layers) == 4, 'Complete outer group replay; early_stop=False')
        self.recomputed = True; self.stage = 'inner_backward'; self.layers = []

    def begin_vjp(self, layer):
        # Weight readiness is independent of whether this no-save fixed-base
        # VJP happens before its layer's first saved-tensor unpack/recompute.
        require(not self.failed and self.window and self.window[0] == 'backward'
                and layer in self.vjp_counts, 'Native VJP belongs to retained backward group')
        self.active_vjps += 1; self.vjp_counts[layer] += 1

    def end_vjp(self):
        require(self.active_vjps > 0, 'Matched native VJP lease')
        self.active_vjps -= 1

    def ready_to_retire(self):
        require(not self.failed and self.window and self.active_vjps == 0, 'No active native weight leases')
        phase, _ = self.window
        require(len(self.layers) == 4 and (phase == 'forward' or
                (self.recomputed and self.stage == 'inner_backward' and all(self.vjp_counts.values()))),
                'Forward complete or all four inner backward layers observed')

    def retired(self):
        self.ready_to_retire()
        self.events.append(('retired', *self.window)); self.window = self.stage = None; self.index += 1


class GroupWeights:
    """Four stable raw slots; ready/consumer-complete/retired are separate states.

    backend is the concrete GPU transport in grouped-owner-transport-v1.py or
    the metadata fake used by the CPU proof. No raw slot changes during a window.
    """
    def __init__(self, backend, gate, *, groups=tuple(range(0, 60, 4)), enabled=False):
        self.cursor = Cursor(groups=groups, enabled=enabled)
        self.backend, self.gate = backend, gate
        self.rows = {}; self.epoch = 0; self.failed = False; self.failures = []
        self.backward_returned = False; self.retire_receipts = []

    def _guard(self, stage, action):
        event = [self.cursor.index, self.epoch, stage, list(self.cursor.window) if self.cursor.window else None]
        result = None; error = None
        try:
            result = action()
        except BaseException as caught:
            error = caught
        try:
            self.gate(event, error)
        except BaseException as caught:
            if error is None: error = caught
        if error is not None:
            self.failed = self.cursor.failed = True
            self.failures.append(dict(stage=stage, type=type(error).__name__, error=str(error)[:512]))
            self.backend.retain_after_failure(error)
            raise error
        return result

    def begin(self, phase, start):
        require(not self.failed and not self.rows, 'Retired previous group before any overwrite')
        self.cursor.begin(phase, start); self.epoch += 1; self.backward_returned = False
        self._guard('preflight_and_FSDP_drain', self.backend.drain)
        for slot, layer in enumerate(range(start, start + 4)):
            row = dict(layer=layer, slot=slot, epoch=self.epoch, input_ready=False,
                       consumers_complete=False, storage_retired=False)
            self.rows[layer] = row
            self._guard('input_' + str(layer), lambda row=row: self.backend.check_input(row))
            self._guard('gather_' + str(layer), lambda row=row: self.backend.gather(row))
            self._guard('ready_' + str(layer), lambda row=row: self.backend.make_ready(row))
            row['input_ready'] = True
        self._guard('all_four_ready', self.backend.check_peak)

    def enter_layer(self, layer):
        require(not self.failed and layer in self.rows and self.rows[layer]['input_ready'], 'Prepared raw input readiness')
        self.cursor.enter_layer(layer)
        self.backend.select(layer, self.rows[layer])

    @contextmanager
    def recompute(self):
        self.cursor.begin_recompute()
        try:
            yield
        except BaseException as error:
            self.failed = self.cursor.failed = True; self.backend.retain_after_failure(error); raise
        else:
            self.cursor.end_recompute()

    @contextmanager
    def vjp(self, layer):
        require(not self.failed and layer in self.rows and self.rows[layer]['input_ready'], 'Exact retained group weight for VJP')
        self.cursor.begin_vjp(layer)
        leased = False
        try:
            self.backend.lease(layer, self.rows[layer]); leased = True
            yield
        except BaseException as error:
            self.failed = self.cursor.failed = True; self.backend.retain_after_failure(error); raise
        finally:
            if leased: self.backend.end_lease(layer, self.rows[layer])
            self.cursor.end_vjp()

    def backward_complete(self):
        require(self.cursor.window and self.cursor.window[0] == 'backward', 'Actual backward boundary')
        self.cursor.ready_to_retire(); self.backward_returned = True

    def retire(self):
        require(not self.failed, 'Failed owners retain all raw buffers and inputs')
        self.cursor.ready_to_retire()
        require(self.cursor.window[0] == 'forward' or self.backward_returned,
                'Backward return is distinct from input readiness')
        self._guard('consumers_and_FSDP_complete', self.backend.drain)
        for row in self.rows.values(): row['consumers_complete'] = True
        # Validate every slot before dropping any view or marking reusable.
        self._guard('all_storage_identities', lambda: [self.backend.validate(row) for row in self.rows.values()])
        self._guard('allocator_peak', self.backend.check_peak)
        self._guard('prepared_cache_release', self.backend.clear_prepared)
        for row in self.rows.values():
            self.backend.retire(row); row['storage_retired'] = True
        self.retire_receipts.append([dict(row) for row in self.rows.values()])
        self.rows.clear(); self.cursor.retired()


if __name__ == '__main__':
    print('{"default_off":true,"GPU_calls":0,"full_training_bound":false}')
