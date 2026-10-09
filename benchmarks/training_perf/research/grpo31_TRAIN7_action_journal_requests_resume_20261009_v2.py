"""Inert per-native-request journaling; no service installer or dispatch path."""
import hashlib
import json
import os
from pathlib import Path
import time
import grpo31_ACTING_action_journal_writer_resume_20261009 as original
codec = original.codec
require, write_all, durable = (original.require, original.write_all, original.durable)
MAX_FRAME_BYTES = len(codec.MAGIC) + 8 + codec.MAX_HEADER + codec.MAX_PAYLOAD + 32 + len(codec.COMMIT)

def streamed_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2 ** 20), b''):
            digest.update(chunk)
    return digest.hexdigest()

class RequestJournals:

    def __init__(self, artifact, original_write, binding, per_request_bytes, combined_bytes):
        self.artifact = Path(artifact)
        self.capture = self.artifact / 'capture'
        self.original_write = original_write
        self.binding = dict(binding)
        self.contexts = {}
        self.closed = set()
        self.used_bytes = 0
        self.folder = None
        self.per_request_bytes = per_request_bytes
        self.combined_bytes = combined_bytes
        require(self.binding['pid'] == os.getpid() and self.binding['policy_version'] == 'base' and self.binding['invocation_id'] and self.binding['activation_nonce'] and self.binding['source_vector_sha256'] and (self.binding['writer_source_sha256'] == streamed_sha(__file__)), 'Actual PID/invocation/activation/source/BASE binding required')
        require(type(per_request_bytes) is int and type(combined_bytes) is int and (per_request_bytes > 0) and (combined_bytes > per_request_bytes), 'Explicit source-reviewed finite artifact quotas')
        self.requests = {}
        self.total_actions = 0

    def reserve(self, count):
        require(type(count) is int and count > 0 and (self.used_bytes + count <= self.combined_bytes), 'Combined capture+journal quota; retain first failure without dropping a record')
        self.used_bytes += count

    def context(self, native, receipt):
        require(native not in self.closed, 'Original native request reuse forbidden')
        if native in self.contexts:
            return self.contexts[native]
        require(receipt['position'] == 0 and receipt['native_request_id'] == native and (receipt['pid'] == self.binding['pid']) and (receipt['invocation_id'] == self.binding['invocation_id']) and (receipt['policy_version'] == 'base') and (type(receipt['prompt_token_count']) is int) and (0 < receipt['prompt_token_count'] <= 32768) and (len(receipt['prompt_sha256']) == 64), 'First actual action carries real native prompt/process/policy binding')
        if self.folder is None:
            self.folder = self.artifact / 'action-journals'
            self.folder.mkdir(mode=448)
        folder = self.folder / ('request-' + str(os.getpid()) + '-' + hashlib.sha256(native.encode()).hexdigest())
        folder.mkdir(mode=448)
        require(native in self.requests, 'Actual native registration authority required')
        binding = {**self.binding, **self.requests[native], 'native_request_id': native, 'prompt_sha256': receipt['prompt_sha256'], 'prompt_token_count': receipt['prompt_token_count']}
        installed = codec.canonical(dict(schema='TRAIN7_per_request_action_journal_install_v1', binding=binding, original_math_and_materialized_record_bytes_unchanged=True, successful_action_fsync_ack_count=0))
        self.reserve(len(installed))
        path = folder / 'actions.journal'
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 384)
        os.fsync(fd)
        directory = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        durable(folder / 'install.json', installed)
        ctx = dict(folder=folder, path=path, fd=fd, binding=binding, pending=[], acked=0, previous=codec.ZERO, bytes=0, timing=dict(materialize_ns=0, frame_encode_ns=0, journal_write_fsync_ns=0))
        self.contexts[native] = ctx
        return ctx

    def write(self, kind, native, position, receipt):
        if kind not in codec.KINDS:
            require(native not in self.contexts or not self.contexts[native]['pending'], 'No native side receipt before its complete action is durable')
            return self.original_write(kind, native, position, receipt)
        ctx = self.context(native, receipt)
        require(type(position) is int and position == ctx['acked'] and (ctx['acked'] < ctx['binding']['requested_max_output_tokens']) and (kind == codec.KINDS[len(ctx['pending'])]) and (receipt['native_request_id'] == native) and (receipt['pid'] == self.binding['pid']) and (receipt['prompt_sha256'] == ctx['binding']['prompt_sha256']) and (receipt['prompt_token_count'] == ctx['binding']['prompt_token_count']), 'Independent exact per-native action order/prompt/PID/original output cap')
        require(self.capture.is_absolute() and self.capture.is_dir() and (not self.capture.stat().st_mode & 63), 'Existing private original capture directory')
        name = f'{kind}-{os.getpid()}-{hashlib.sha256(native.encode()).hexdigest()[:24]}-{position}.json'
        began = time.perf_counter_ns()
        payload = codec.canonical(receipt)
        require(len(payload) <= 4096, 'Source-reviewed fixed record schema byte guard; retain first failure')
        self.reserve(len(payload))
        fd = os.open(self.capture / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 384)
        try:
            write_all(fd, payload)
        finally:
            os.close(fd)
        ctx['timing']['materialize_ns'] += time.perf_counter_ns() - began
        ctx['pending'].append(dict(kind=kind, name=name, payload=payload))
        if kind == 'current-head-worker':
            require(sum((len(row['payload']) for row in ctx['pending'])) <= 8192 and self.total_actions < 786432, 'Explicit source-reviewed full triplet and original numeric observation ceilings')
            raw, worker, committed = (json.loads(row['payload']) for row in ctx['pending'])
            require(raw['selected_token_id'] == worker['sampled_token_id'] == committed['selected_token_id'] and raw['current_native_logprob'] == committed['current_native_logprob'] and (committed['raw_current_receipt'] == ctx['pending'][0]['name']) and (committed['raw_current_receipt_sha256'] == hashlib.sha256(ctx['pending'][0]['payload']).hexdigest()), 'Original token/CURRENT/raw-file SHA dependency preserved')
            began = time.perf_counter_ns()
            packet, digest = codec.frame(ctx['acked'], ctx['previous'], ctx['binding'], ctx['pending'])
            require(ctx['bytes'] + len(packet) <= self.per_request_bytes, 'Per-request journal quota; retain partial failure')
            self.reserve(len(packet))
            ctx['timing']['frame_encode_ns'] += time.perf_counter_ns() - began
            began = time.perf_counter_ns()
            write_all(ctx['fd'], packet)
            os.fsync(ctx['fd'])
            ctx['timing']['journal_write_fsync_ns'] += time.perf_counter_ns() - began
            self.total_actions += 1
            ctx['acked'] += 1
            ctx['previous'] = digest
            ctx['pending'] = []
            ctx['bytes'] += len(packet)
        return name

    def finish(self, native):
        require(native not in self.closed, 'Original native completion reuse forbidden')
        if native not in self.contexts:
            return
        ctx = self.contexts[native]
        require(not ctx['pending'] and 0 < ctx['acked'] <= ctx['binding']['requested_max_output_tokens'], 'Complete actually executed fsync prefix before native finish')
        marker = codec.canonical(dict(schema='TRAIN7_per_request_executed_fsync_completion_v1', binding=ctx['binding'], native_request_id=native, successful_action_fsync_ack_count=ctx['acked'], pending_actions=0, last_acknowledged_frame_sha256=ctx['previous'], journal_sha256=streamed_sha(ctx['path']), complete_frame_alone_proves_fsync_return=False, native_terminal_side_receipts_unchanged=True, timing_ns=ctx['timing']))
        self.reserve(len(marker))
        os.close(ctx['fd'])
        durable(ctx['folder'] / 'completed.json', marker)
        directory = os.open(ctx['folder'], os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        self.closed.add(native)
        del self.contexts[native]

    def require_committed_worker_return(self):
        require(all((not ctx['pending'] for ctx in self.contexts.values())), 'No original synchronous worker return with undurable actions')

    def register_request(self, request):
        native = request.req_id
        params = request.sampling_params
        ids = request.prompt_token_ids
        require(type(native) is str and 0 < len(native.encode()) <= 256 and (native not in self.requests) and (native not in self.closed) and (params.n == 1) and (0 < len(ids) <= 32768), 'Source-bound original one-choice native request and finite IDs')
        capacity = params.ignore_eos is True
        if capacity:
            require(not self.requests and params.max_tokens == 16384 and (params.seed == 42) and (ids == [2] + [235] * 16383), 'Only first unchanged exact balanced capacity request permits 16384 outputs')
            role = 'original_balanced_capacity'
        else:
            require(params.ignore_eos is False and type(params.max_tokens) is int and (0 < params.max_tokens <= 2048), 'Every original ACTING episode request retains its 2048 ceiling')
            role = 'original_ACTING_episode'
        digest = hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()
        self.requests[native] = dict(original_request_role=role, requested_max_output_tokens=params.max_tokens, registered_prompt_sha256=digest, registered_prompt_token_count=len(ids), capacity_ignore_eos=capacity, original_request_seed=params.seed)
