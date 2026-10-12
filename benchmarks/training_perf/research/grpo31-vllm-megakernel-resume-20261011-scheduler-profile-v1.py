"""Default-off bounded CUDA-event observer of actual native model dispatch.

No imports of CUDA/frameworks and no launches. Root's owned actor lifecycle binds
an existing CUDA module and registers already-validated original request IDs.
"""
import json
import time


class DecodeProfile:
    def __init__(self, *, cuda, policy_epoch, enabled=False, clock=time.monotonic):
        if not enabled:
            raise ValueError('Root-owned explicit activation required')
        if not isinstance(policy_epoch, str) or not policy_epoch:
            raise ValueError('Actual immutable policy epoch required')
        self.cuda, self.epoch, self.clock = cuda, policy_epoch, clock
        self.requests = {}
        self.rows = []
        self.pending = []
        self.started = None
        self.error = None
        self.closed = False

    def register(self, request_id, *, seed, prompt_ids_sha256, prompt_tokens, requested_output, policy_epoch):
        if self.closed or len(self.requests) >= 6 or request_id in self.requests:
            raise ValueError('At most six unique original native requests')
        if (seed not in range(2026092900, 2026092906) or requested_output != 2048
                or not 0 < prompt_tokens <= 32767 or policy_epoch != self.epoch
                or not isinstance(prompt_ids_sha256, str) or len(prompt_ids_sha256) != 64):
            raise ValueError('Exact original K6 seed/cap, 32K rendered prompt and immutable epoch')
        if any(row['seed'] == seed for row in self.requests.values()):
            raise ValueError('No duplicate original seed')
        self.requests[request_id] = dict(seed=seed, prompt_ids_sha256=prompt_ids_sha256,
            prompt_tokens=prompt_tokens, requested_output=requested_output,
            granted_output=min(requested_output, 32768-prompt_tokens), policy_epoch=policy_epoch)

    def begin(self, runner, scheduler, batch, descriptor, dummy_run):
        """Called immediately before actual native eager/piecewise/full dispatch."""
        if self.closed or self.error or dummy_run or len(self.rows) >= 64:
            return None
        try:
            now = self.clock()
            if self.started is not None and now-self.started >= 30:
                self.closed = True
                return None
            scheduled = scheduler.num_scheduled_tokens
            ids = list(batch.req_ids)
            if (not 1 <= len(ids) <= 2 or any(r not in self.requests for r in ids)
                    or any(scheduled[r] != 1 for r in ids) or batch.has_prefill):
                return None
            if self.started is None:
                self.started = now
            positions = [int(runner.req_states.num_computed_tokens_np[
                         runner.req_states.req_id_to_index[r]]) for r in ids]
            if any(p < self.requests[r]['prompt_tokens'] or p >= 32768 for r,p in zip(ids, positions)):
                raise ValueError('Actual CPU request position outside registered decode/32K window')
            # Stream-local events bracket existing dispatch and its dependency waits.
            # They do not time unrelated streams that native code fails to join.
            start, end = self.cuda.Event(enable_timing=True), self.cuda.Event(enable_timing=True)
            row = dict(index=len(self.rows), native_request_ids=ids, positions=positions,
                       graph_mode=str(descriptor.cg_mode), rows=len(ids),
                       scheduled_tokens=[scheduled[r] for r in ids], policy_epoch=self.epoch,
                       host_begin=now, host_end=None, cuda_ms=None)
            self.rows.append(row)
            self.pending.append((start, end, row))
            stream = self.cuda.current_stream()
            start.record(stream)
            return start, end, row, stream
        except Exception as exc:
            self.error = type(exc).__name__ + ': ' + str(exc)[:512]
            return None

    def end(self, ticket):
        if ticket is None:
            return
        try:
            _, end, row, stream = ticket
            end.record(stream)
            row['host_end'] = self.clock()
        except Exception as exc:
            self.error = type(exc).__name__ + ': ' + str(exc)[:512]

    def retire(self):
        """Root calls after request completion and native owned stream joins.

        No blocking synchronization here: an unfinished event is an explicit hold.
        No actor tensors, parameters or KV contents are copied to the CPU.
        """
        self.closed = True
        for start, end, row in self.pending:
            if row['host_end'] is None or not end.query():
                raise RuntimeError('Owned native stream completion required before event retirement')
            row['cuda_ms'] = float(start.elapsed_time(end))
        self.pending.clear()
        result = dict(schema='grpo31_actual_native_decode_stream_events_v1',
            rows=self.rows, registered_requests=self.requests, error=self.error,
            max_steps=64, max_collection_seconds=30, max_event_objects=128,
            excludes='prefill, logits/sampler, HTTP/durable ack, tool, reward and learner',
            metric='stream interval around native model dispatch through KV connector finish',
            kernel_level_attribution=False, fullcycle_or_quality_qualified=False)
        if len(json.dumps(result).encode()) > 256*1024:
            raise RuntimeError('Bounded 256KiB metadata export required')
        return result


if __name__ == '__main__':
    print('DEFAULT_OFF_NATIVE_DECODE_EVENT_OBSERVER; ROOT_ACTOR_BINDING_REQUIRED')
