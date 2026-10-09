"""Opt-in original records staged then durably journaled before worker return."""
import hashlib
import json
import os
from pathlib import Path
import time

import grpo31_ACTING_observer_profile_action_journal_resume_20261009 as codec

HERE = Path(__file__).resolve().parent
PREP = HERE/'grpo31-ACTING-action-journal-runtime-preparation-v1.json'


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_all(fd, payload):
    view = memoryview(payload)
    while view:
        count = os.write(fd, view); require(count > 0, 'Exact journal/staged write progress'); view = view[count:]


def durable(path, payload):
    fd = os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
    try: write_all(fd, payload); os.fsync(fd)
    finally: os.close(fd)


class ActionWriter:
    def __init__(self, head, plan, authority):
        self.head = head; self.artifact = head._artifact; self.capture = self.artifact/'capture'
        self.folder = self.artifact/'action-journal'; self.folder.mkdir(mode=0o700)
        self.pid = os.getpid(); self.invocation = os.environ['INVOCATION_ID']; self.native = None
        self.pending = []; self.acked = 0; self.previous = codec.ZERO; self.closed = False
        self.journal_bytes = 0
        self.timing = dict(materialize_ns=0, frame_encode_ns=0, journal_write_fsync_ns=0)
        self.binding = dict(schema='ACTING_native_action_journal_actual_invocation_v1',
            pid=self.pid, invocation_id=self.invocation, service_manifest_sha256=sha(self.artifact/'manifest.json'),
            source_vector_sha256=hashlib.sha256(codec.canonical(head._manifest['source_sha256'])).hexdigest(),
            writer_source_sha256=sha(__file__), framing_source_sha256=sha(codec.__file__),
            runtime_preparation_sha256=sha(PREP), runtime_admission_sha256=sha(authority),
            request_body_sha256=plan['request_body_sha256'], base_checkpoint_sha256=head.BASE_SHA,
            density_basis=head.BASIS, durability_contract='Three contemporaneous original record bytes in one fsynced complete-action frame before worker postprocess returns.')
        self.path = self.folder/('actions-'+str(self.pid)+'.journal')
        self.fd = os.open(self.path, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
        os.fsync(self.fd)
        directory = os.open(self.folder, os.O_RDONLY|os.O_DIRECTORY)
        try: os.fsync(directory)
        finally: os.close(directory)
        self.original_write = head.ordinary._write
        durable(self.folder/('install-'+str(self.pid)+'.json'), codec.canonical(dict(
            schema='ACTING_action_journal_install_v1', binding=self.binding,
            native_CURRENT_math_functions_unchanged=True, intermediate_file_fsync_return_order_changed=True,
            original_raw_file_SHA_read_served_by_staged_identical_bytes=True,
            actual_CPU_screen_C0=plan['CPU_screen_C0'], successful_action_fsync_ack_count=0)))

    def write(self, kind, native, position, receipt):
        require(not self.closed, 'One bounded native request only')
        if kind not in codec.KINDS:
            require(not self.pending, 'No side receipt while an action awaits durable commit')
            return self.original_write(kind, native, position, receipt)
        require(type(position) is int and position == self.acked and self.acked < 2048
            and kind == codec.KINDS[len(self.pending)], 'Exact synchronous original action order/finite cap')
        if self.native is None: self.native = native
        require(native == self.native and receipt['native_request_id'] == native and receipt['pid'] == self.pid,
            'Exact actual resident native request and PID')
        require(self.capture.is_absolute() and self.capture.is_dir() and not self.capture.stat().st_mode & 0o077,
            'Existing private original capture directory')
        name = f'{kind}-{self.pid}-{hashlib.sha256(native.encode()).hexdigest()[:24]}-{position}.json'
        began = time.perf_counter_ns(); payload = codec.canonical(receipt)
        fd = os.open(self.capture/name, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
        try: write_all(fd, payload)
        finally: os.close(fd)
        self.timing['materialize_ns'] += time.perf_counter_ns()-began
        self.pending.append(dict(kind=kind, name=name, payload=payload))
        if kind == 'current-head-worker':
            raw, worker, committed = (json.loads(row['payload']) for row in self.pending)
            require(raw['selected_token_id'] == worker['sampled_token_id'] == committed['selected_token_id']
                and raw['current_native_logprob'] == committed['current_native_logprob']
                and committed['raw_current_receipt'] == self.pending[0]['name']
                and committed['raw_current_receipt_sha256'] == hashlib.sha256(self.pending[0]['payload']).hexdigest(),
                'Original actually committed token/CURRENT/raw-byte SHA dependency')
            began = time.perf_counter_ns()
            packet, digest = codec.frame(self.acked, self.previous, self.binding, self.pending)
            require(self.journal_bytes+len(packet) <= 8*2**20, 'Bounded8MiB journal; retain first quota failure')
            self.timing['frame_encode_ns'] += time.perf_counter_ns()-began
            began = time.perf_counter_ns(); write_all(self.fd, packet); os.fsync(self.fd)
            self.timing['journal_write_fsync_ns'] += time.perf_counter_ns()-began
            # This state advances only after this actual invocation's successful
            # fsync returns; bytes alone do not earn the acknowledgement.
            self.acked += 1; self.previous = digest; self.pending = []
            self.journal_bytes += len(packet)
        return name

    def finish(self, native):
        if native != self.native: return
        require(not self.closed and not self.pending and 0 < self.acked <= 2048,
            'Complete actual fsync-acknowledged action prefix before finish')
        os.close(self.fd); self.closed = True
        durable(self.folder/('completed-'+str(self.pid)+'.json'), codec.canonical(dict(
            schema='ACTING_action_journal_executed_fsync_completion_v1', binding=self.binding,
            native_request_id=native, successful_action_fsync_ack_count=self.acked,
            last_acknowledged_frame_sha256=self.previous, journal_sha256=sha(self.path),
            pending_actions=0, complete_frame_alone_proves_fsync_return=False,
            native_terminal_side_receipts_unchanged=True, timing_ns=self.timing)))
        directory = os.open(self.folder, os.O_RDONLY|os.O_DIRECTORY)
        try: os.fsync(directory)
        finally: os.close(directory)


def install():
    plan = json.loads(PREP.read_text())
    for path, digest in plan['source_sha256'].items(): require(sha(path) == digest, 'Pinned journal source/gate')
    authority = Path(os.environ['GRPO_LAB_ACTING_OBSERVER_PROFILE_ADMISSION']).resolve()
    admitted = json.loads(authority.read_text())
    require(admitted['schema'] == 'ACTING_action_journal_runtime_admission_v1'
        and admitted['root_authorized_once'] is True and admitted['mode'] == 'journal'
        and admitted['held_preparation_sha256'] == sha(PREP)
        and admitted['request_body_sha256'] == plan['request_body_sha256'], 'Actual fresh root journal authority')
    import native_current_head_capture_v1 as head
    head.install()
    require(head._manifest['policy_version'] == 'base' and head._manifest['acting_observer_profile_mode'] == 'journal'
        and head._manifest['acting_observer_profile_admission'] == {'path': str(authority), 'sha256': sha(authority)}
        and head._manifest['source_sha256'].get(str(Path(__file__).relative_to(head.source.ROOT))) == sha(__file__),
        'Exact original immutable BASE source/manifest role')
    writer = ActionWriter(head, plan, authority)
    head.ordinary._write = writer.write
    original_postprocess = head.ordinary.capture_postprocess
    def committed(*args, **kwargs):
        result = original_postprocess(*args, **kwargs)
        require(not writer.pending, 'No worker output return with an undurable staged action')
        return result
    head.ordinary.capture_postprocess = committed
    import vllm30_v2_resident_hook_v5 as resident
    original_finish = resident.after_request_finished
    def finished(runner, native):
        writer.finish(native)
        return original_finish(runner, native)
    resident.after_request_finished = finished
