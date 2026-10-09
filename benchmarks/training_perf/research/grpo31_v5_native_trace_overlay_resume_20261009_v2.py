"""Held native ACTING observer: timestamps/NVTX only; original v5 calls remain intact."""
from __future__ import annotations
import contextlib
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import sys
import time
import types

DOMAIN = 'grpo31_v5_native_trace'
WINDOW = 'ACTING_NATIVE_WINDOW'
MAGIC = b'G31TRC1!'
MAX_ACTIONS = 64
MAX_SECONDS = 30
MAX_BYTES = 256 * 2**20
HEADER = struct.Struct('<8sQQQQQQ')
STAGES = ('execute_model', 'sample_tokens', 'native_sampler_current', 'raw_logits_d2h',
          'independent_current_score', 'capture_postprocess', 'journal_write', 'journal_fsync',
          'ordinary_validation_D2H_completion', 'manifest_hash', 'raw_record_hash')
EVENT = struct.Struct('<QQQQQ')
BUFFER_BYTES = 64 * 2**10
MAX_EVENTS = (BUFFER_BYTES - 4096) // EVENT.size


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path, ceiling):
    path = Path(path)
    require(path.stat().st_size <= ceiling, 'Declared source hash byte ceiling')
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


class Observer:
    def __init__(self, plan, nvtx, buffer):
        self.plan, self.nvtx, self.buffer = plan, nvtx, buffer
        self.native = None
        self.started = self.ended = self.actions = self.events = self.dropped = 0
        self.range = None
        self.reason = 0
        self.position = 0
        self.failed = False
        self._publish()

    def _publish(self):
        self.buffer[80] = 1
        HEADER.pack_into(self.buffer, 0, MAGIC, os.getpid(), self.started, self.ended,
                         self.actions, self.events, self.dropped)
        self.buffer[80] = 0

    def start(self, native):
        require(self.native is None, 'Only one selected native request')
        self.native = native
        self.started = time.perf_counter_ns()
        try:
            self.range = self.nvtx.start_range(WINDOW, domain=DOMAIN)
        except Exception:
            self.failed = True
        self._publish()

    def active(self):
        if not self.started or self.ended or self.failed:
            return False
        if time.perf_counter_ns() - self.started >= MAX_SECONDS * 10**9:
            self.stop(2)
            return False
        return True

    def stop(self, reason):
        if not self.started or self.ended:
            return
        self.ended = time.perf_counter_ns()
        self.reason = reason
        try:
            self.nvtx.end_range(self.range)
        except Exception:
            self.failed = True
        struct.pack_into('<Q', self.buffer, 64, reason)
        self._publish()

    @contextlib.contextmanager
    def span(self, stage):
        if not self.active():
            yield
            return
        began = time.perf_counter_ns()
        handle = self.nvtx.start_range(stage, domain=DOMAIN, payload=self.position)
        try:
            yield
        finally:
            ended = time.perf_counter_ns()
            self.nvtx.end_range(handle)
            if self.events < MAX_EVENTS:
                EVENT.pack_into(self.buffer, 4096 + self.events * EVENT.size,
                                STAGES.index(stage), self.position, began, ended, self.actions)
                self.events += 1
            else:
                self.dropped += 1
            self._publish()
            self.active()

    def call(self, stage, original, *args, **kwargs):
        # An annotation failure must not suppress, repeat or replace the native call.
        try:
            scope = self.span(stage)
            scope.__enter__()
        except Exception:
            self.failed = True
            scope = None
        try:
            return original(*args, **kwargs)
        finally:
            if scope is not None:
                try:
                    scope.__exit__(None, None, None)
                except Exception:
                    self.failed = True

    def committed(self, native, position):
        if native == self.native and self.started and not self.ended:
            require(position == self.actions, 'Contiguous observed native action prefix')
            self.actions += 1
            self.position = self.actions
            self._publish()
            if self.actions == MAX_ACTIONS:
                self.stop(1)

    def terminal(self, native):
        if native == self.native:
            self.stop(3)


def wrapped(observer, stage, original):
    def timed(*args, **kwargs):
        return observer.call(stage, original, *args, **kwargs)
    timed.__wrapped__ = original
    return timed


def bind_imports(plan, head):
    # Once during first ordinary registration, before any trace starts. No tensor read.
    native = [item for item in plan['loaded_imports'] if item['native_library']]
    require(len(native) == 1 and native[0]['module'] == 'vllm._C_stable_libtorch',
            'Exact installed native Marlin module, not the unrelated vllm._C path')
    rows = []
    maps = Path('/proc/self/maps').read_text()
    for item in plan['loaded_imports']:
        module = sys.modules.get(item['module'])
        require(module is not None, 'Required native module actually imported')
        path = Path(module.__file__).resolve()
        require(str(path) == item['path'], 'Actual imported path matches admitted source')
        before = path.stat()
        digest = sha(path, item['max_bytes'])
        after = path.stat()
        require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
                and digest == item['sha256'], 'Actual next-epoch imported file fresh digest')
        mapped = []
        if item['native_library']:
            for line in maps.splitlines():
                parts = line.split(maxsplit=5)
                if len(parts) == 6 and parts[5] == str(path):
                    major, minor = (int(v, 16) for v in parts[3].split(':'))
                    require(os.makedev(major, minor) == before.st_dev and int(parts[4]) == before.st_ino,
                            'Native library actual mapping identity joins freshly hashed file')
                    mapped.append(parts[:5])
            require(mapped, 'Native library must be mapped in actual worker')
        rows.append(dict(module=item['module'], path=str(path), sha256=digest,
                         bytes=after.st_size, maps=mapped))
    fields = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
    return dict(schema='grpo31_v5_actual_native_import_witness_v2', pid=os.getpid(),
                process_start_ticks=int(fields[19]), cgroup=Path('/proc/self/cgroup').read_text(),
                invocation_id=os.environ['INVOCATION_ID'], actor_id=head._manifest['id'],
                declared_GPU_UUIDs=head._manifest['resource_request']['gpu_uuids'],
                actual_GPU_owner_join='Root must join this PID/start/cgroup to live allocated UUID evidence',
                manifest_sha256=sha(head._artifact/'manifest.json', 2**20),
                imports=rows, scope='Next actual worker import paths/file digests/mapping identity; not full resident weight equivalence')


def install():
    path = os.environ.get('GRPO31_V5_NATIVE_TRACE_ADMISSION')
    if not path:
        return
    plan = json.loads(Path(path).read_text())
    require(plan['schema'] == 'grpo31_v5_native_trace_runtime_admission_v1'
            and plan['root_authorized_once'] is True and plan['diagnostic_only'] is True
            and plan['acting_only'] is True and plan['max_actions'] == MAX_ACTIONS
            and plan['max_seconds'] == MAX_SECONDS and plan['max_trace_bytes'] == MAX_BYTES,
            'Explicit bounded original ACTING diagnostic authority')
    import native_current_head_capture_v1 as head
    require(head._manifest['id'] == plan['actor_id'] and head._manifest['policy_version'] == 'base'
            and head._manifest['grpo31_v5_native_trace_admission'] ==
            dict(path=str(Path(path).resolve()), sha256=sha(path, 2**20)),
            'Actual actor original authority must bind trace admission')
    require(head._manifest['actor_argv'] == plan['original_actor_argv'],
            'Preserved original native ACTING model configuration')
    for source, digest in plan['source_sha256'].items():
        require(sha(source, 2**20) == digest, 'Frozen compact overlay and original source closure')
    # Buffer is precreated on admitted tmpfs. All callback writes below are memory writes.
    fd = os.open(plan['buffer_path'], os.O_RDWR | os.O_NOFOLLOW)
    stat = os.fstat(fd)
    require(stat.st_uid == os.getuid() and stat.st_size == BUFFER_BYTES
            and stat.st_ino == plan['buffer_inode'] and stat.st_dev == plan['buffer_device'],
            'Exclusive preallocated observer memory identity')
    buffer = mmap.mmap(fd, BUFFER_BYTES)
    os.close(fd)
    import nvtx
    observer = Observer(plan, nvtx, buffer)
    bound = False
    original_register = head.ordinary.register
    def register(runner, request):
        nonlocal bound
        result = original_register(runner, request)
        if head.ordinary.classify_request(request):
            return result
        if not bound:
            witness = bind_imports(plan, head)
            target = head._artifact / 'native-trace-import-witness.json'
            with target.open('x') as stream:
                json.dump(witness, stream, sort_keys=True)
            bound = True
        if observer.native is None and request.sampling_params.max_tokens == 2048:
            selected = json.loads(Path(plan['selection_path']).read_text())
            require(selected['schema'] == 'grpo31_v5_original_ACTING_selection_v1'
                    and selected['actor_id'] == head._manifest['id']
                    and selected['invocation_id'] == os.environ['INVOCATION_ID']
                    and selected['original_ACTING_phase_verified'] is True
                    and selected['original_source_producer_sha256'] == plan['selection_producer_sha256'],
                    'Original eligible ACTING phase selection; output capacity is not phase proof')
            actual = runner._grpo_v2_requests[request.req_id]
            if actual['prompt_sha256'] == selected['prompt_sha256'] and actual['prompt_token_count'] == selected['prompt_token_count']:
                require(request.sampling_params.max_tokens == 2048, 'Original ACTING output cap')
                metadata = dict(native_request_id=request.req_id, prompt_sha256=actual['prompt_sha256'],
                                prompt_token_count=actual['prompt_token_count'], invocation_id=os.environ['INVOCATION_ID'],
                                selection_sha256=sha(plan['selection_path'], 2**20))
                raw = json.dumps(metadata, sort_keys=True).encode()
                require(len(raw) < 2048, 'Fixed memory identity metadata ceiling')
                buffer[128:128+len(raw)] = raw
                struct.pack_into('<Q', buffer, 72, len(raw))
                observer.start(request.req_id)
        return result
    head.ordinary.register = register
    for name, stage in [('observe_native_call', 'native_sampler_current'), ('raw_bytes', 'raw_logits_d2h'),
                        ('independent_logprob', 'independent_current_score')]:
        setattr(head, name, wrapped(observer, stage, getattr(head, name)))
    head._original_postprocess = wrapped(observer, 'ordinary_validation_D2H_completion', head._original_postprocess)
    head.ordinary.capture_postprocess = wrapped(observer, 'capture_postprocess', head.ordinary.capture_postprocess)
    original_sha = head.source.sha
    def timed_sha(path):
        stage = 'manifest_hash' if Path(path) == head._artifact/'manifest.json' else 'raw_record_hash'
        return observer.call(stage, original_sha, path)
    timed_sha.__wrapped__ = original_sha
    head.source.sha = timed_sha
    original_write = head.ordinary._write
    def write(kind, native, position, receipt):
        result = observer.call('journal_write', original_write, kind, native, position, receipt)
        if kind == 'current-head-worker':
            try:
                observer.committed(native, position)
            except Exception:
                observer.failed = True
        return result
    write.__wrapped__ = original_write
    head.ordinary._write = write
    import grpo31_TRAIN7_action_journal_requests_resume_20261009_v5 as journal
    original_journal_write = journal.RequestJournals.write
    class JournalOS:
        def __getattr__(self, name):
            return getattr(os, name)
        def fsync(self, fd):
            return observer.call('journal_fsync', os.fsync, fd)
    # Keep exact original code/defaults/closure; only its local OS dependency is annotated.
    globals_copy = dict(original_journal_write.__globals__, os=JournalOS())
    replacement = types.FunctionType(original_journal_write.__code__, globals_copy,
                                     original_journal_write.__name__, original_journal_write.__defaults__,
                                     original_journal_write.__closure__)
    replacement.__wrapped__ = original_journal_write
    journal.RequestJournals.write = replacement
    import vllm30_v2_resident_hook_v5 as resident
    original_finished = resident.after_request_finished
    def finished(runner, native):
        try:
            return original_finished(runner, native)
        finally:
            try:
                observer.terminal(native)
            except Exception:
                observer.failed = True
    finished.__wrapped__ = original_finished
    resident.after_request_finished = finished
    runner_module = sys.modules['vllm.v1.worker.gpu.model_runner']
    for name in ['execute_model', 'sample_tokens']:
        original = getattr(runner_module.GPUModelRunner, name)
        setattr(runner_module.GPUModelRunner, name, wrapped(observer, name, original))
    head._grpo31_native_trace_observer = observer
