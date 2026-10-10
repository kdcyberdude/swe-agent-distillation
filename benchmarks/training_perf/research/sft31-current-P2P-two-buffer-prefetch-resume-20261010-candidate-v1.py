"""Default-off forward-only two-buffer owner; framework supplied by admitted caller.

No weight math changes. Backward gathers remain synchronous. Failed mandatory
joins retain the owner, buffers, inputs, Work and native cache until process exit.
"""
import hashlib
import importlib.util
from pathlib import Path

V1 = Path(__file__).with_name("sft31-current-P2P-layer-sharded-owner-resume-20261010-candidate-v1.py")
V1_SHA = "3200c63e0994684f10ecf0f8b200892621196156284910e3f2515e2e61eb436e"
if hashlib.sha256(V1.read_bytes()).hexdigest() != V1_SHA:
    raise ValueError("Exact frozen layer geometry/loader source required")
_spec = importlib.util.spec_from_file_location("private_frozen_byte_shards", V1)
baseline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(baseline)
require = baseline.require
WORLD, LOCAL_BYTES, LAYER_BYTES = baseline.WORLD, baseline.LOCAL_BYTES, baseline.LAYER_BYTES
CAP = LOCAL_BYTES + 2 * LAYER_BYTES
FAILED_OWNERS = []  # At most one owner per rank/process; never release failed joins.


def owner_class(original):
    class TwoBufferOwner(baseline.owner_class(original)):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.raw_cap_bytes = CAP
            self.slots, self.current_slot = [], None
            self.prefetch_stream = self.torch.cuda.Stream(device=self.device)
            self.phase_serial = 0
            self.issue_ledger, self.cleanup_errors = [], []
            self.async_started = self.async_returned = 0
            self.Work_wait_started = self.Work_wait_returned = 0
            self.byte_checks_started = self.byte_checks_returned = 0
            self.slot_errors = 0
            self.retention_required = self.slots_released = False
            self.shared_streams_verified = False

        def poison(self, stage, error):
            self.retention_required = True
            if len(self.cleanup_errors) < 16:
                self.cleanup_errors.append({"stage": stage, "type": type(error).__name__, "message": str(error)[:512]})
            if not any(owner is self for owner in FAILED_OWNERS):
                FAILED_OWNERS.append(self)

        def preload_all_shards(self):
            super().preload_all_shards()
            for index in range(2):
                value = self.torch.empty(LAYER_BYTES, dtype=self.torch.uint8, device=self.device)
                self.slots.append({"index": index, "buffer": value, "identity": original.tensor_identity(value),
                                   "epoch": 0, "state": "FREE", "output": None, "input": None,
                                   "work": None, "ready": None, "key": None, "checked": False})
            require(self.slots[0]["buffer"].data_ptr() != self.slots[1]["buffer"].data_ptr(), "Private distinct slot allocations")
            self.gather_bytes = 2 * LAYER_BYTES
            self.raw_bytes = self.persistent_local_bytes + self.gather_bytes
            self.raw_peak_bytes = self.raw_bytes
            require(self.raw_bytes == CAP, "Exact persistent plus two maximum layer buffers")

        def begin_phase(self, phase):
            require(not self.retention_required, "Failed owner cannot resume")
            require(all(slot["state"] in ("FREE", "CURRENT") for slot in self.slots), "No prefetch across phase boundary")
            super().begin_phase(phase)
            self.phase_serial += 1

        def _key(self, layer, visit, slot):
            return (self.generation, self.phase_serial, self.phase, visit, layer, slot["index"], slot["epoch"])

        def _fresh(self):
            slot = self.current_slot
            require(not self.retention_required and slot is not None and slot["state"] == "CURRENT"
                    and slot["key"] == self._key(self.current_layer, self.visit_index - 1, slot)
                    and original.tensor_identity(slot["buffer"]) == slot["identity"]
                    and slot["output"] is self.layer_buffer, "Current generation/phase/visit/layer/slot epoch")
            return slot

        def mark_stream(self):
            stream = self.torch.cuda.current_stream(self.device)
            if stream not in self.used_streams:
                self.used_streams.append(stream)
            if self.layer_buffer is not None:
                self.layer_buffer.record_stream(stream)

        def _issue(self, layer, asynchronous):
            require(not self.retention_required and len(self.issue_ledger) < 237, "Admitted warm/Adam1 gather bound")
            free = [slot for slot in self.slots if slot["state"] == "FREE"]
            require(free, "No overwrite of current or pending slot")
            slot = free[0]
            item = self.layers[layer]
            value, identity = self.local_shards[layer]
            require(original.tensor_identity(value) == identity, "Original retained input shard identity")
            require(original.tensor_identity(slot["buffer"]) == slot["identity"], "Free slot cannot mutate outside its declared epoch write")
            slot.update(epoch=slot["epoch"] + 1, state="INFLIGHT", input=value,
                        output=slot["buffer"].narrow(0, 0, item["bytes"]), work=None, ready=None, checked=False)
            slot["key"] = self._key(layer, self.visit_index, slot)
            self.issue_ledger.append({"ordinal": len(self.issue_ledger), "generation": self.generation,
                                     "phase_serial": self.phase_serial, "phase": self.phase,
                                     "visit": self.visit_index, "layer": layer, "slot": slot["index"],
                                     "slot_epoch": slot["epoch"], "bytes": item["bytes"],
                                     "shard_bytes": item["shard_bytes"], "async": asynchronous})
            try:
                stream = self.prefetch_stream if asynchronous else self.torch.cuda.current_stream(self.device)
                if asynchronous:
                    # Allocation/setup dependency only; current body has not begun.
                    stream.wait_stream(self.torch.cuda.current_stream(self.device))
                with self.torch.cuda.stream(stream):
                    slot["buffer"].record_stream(stream)
                    value.record_stream(stream)
                    self.gather_calls_started += 1
                    if asynchronous:
                        self.async_started += 1
                    work = self.dist.all_gather_into_tensor(slot["output"], value, group=self.group, async_op=asynchronous)
                    slot["work"] = work
                    # Epoch owns this one declared write; snapshot after host API.
                    slot["identity"] = original.tensor_identity(slot["buffer"])
                    self.gather_calls_returned += 1
                    if asynchronous:
                        self.async_returned += 1
                        require(isinstance(work, self.dist.distributed_c10d.Work), "Async gather must retain actual Work")
                        self.Work_wait_started += 1
                        require(work.wait() is not False, "Prefetch issuing-stream Work.wait failed")
                        self.Work_wait_returned += 1
                    event = self.torch.cuda.Event()
                    slot["ready"] = event
                    event.record(stream)
                slot["state"] = "READY"
            except BaseException as error:
                self.poison("issue_or_ready", error)
                raise
            return slot

        def _retire_current(self):
            slot = self.current_slot
            if slot is None:
                return
            try:
                for stream in self.used_streams:
                    self.eviction_sync_calls += 1
                    stream.synchronize()
                self.native.clear_native_marlin_gpu_cache()
                self.raw_items.clear()
            except BaseException as error:
                self.poison("consumer_retirement", error)
                raise
            slot.update(state="FREE", output=None, input=None, work=None, ready=None, key=None, checked=False)
            self.current_slot, self.layer_buffer, self.current_layer = None, None, None
            self.used_streams.clear()

        def enter_layer(self, layer):
            require(self.active and self.phase is not None and not self.retention_required, "Active healthy explicit phase")
            if self.visits and self.visits[-1] == (self.phase, layer):
                self._fresh()
                return
            require(self.visit_index < 60 and layer == self.phase_order[self.visit_index], "Original monotonic layer sequence")
            if self.current_layer == layer:
                # Last forward/first backward (and vice versa) uses identical bytes.
                self.current_slot["key"] = self._key(layer, self.visit_index, self.current_slot)
            else:
                pending = [slot for slot in self.slots if slot["state"] == "READY"
                           and slot["key"] == self._key(layer, self.visit_index, slot)]
                require(len(pending) <= 1, "One exact next layer prefetch")
                self._retire_current()
                slot = pending[0] if pending else self._issue(layer, False)
                try:
                    require(original.tensor_identity(slot["buffer"]) == slot["identity"], "Slot allocation geometry/version unchanged")
                    # Caller waits only on promotion, after inherited broad joins.
                    self.torch.cuda.current_stream(self.device).wait_event(slot["ready"])
                    self.current_slot, self.layer_buffer, self.current_layer = slot, slot["output"], layer
                    slot["state"] = "CURRENT"
                    for entry in self.layers[layer]["entries"]:
                        n, k = entry["shape"]
                        q = self.layer_buffer.narrow(0, entry["qoffset"], entry["qbytes"]).view(self.torch.int32).reshape(n, k // 8)
                        scales = self.layer_buffer.narrow(0, entry["soffset"], entry["sbytes"]).view(self.torch.bfloat16).reshape(n, k // 32)
                        self.raw_items[entry["key"]] = ((q, scales), tuple(original.tensor_identity(t) for t in (q, scales)))
                    self.collective_layers.append((self.phase, layer))
                except BaseException as error:
                    self.poison("promotion", error)
                    raise
            self.mark_stream()
            self.visits.append((self.phase, layer))
            self.visit_index += 1

        def check_current_bytes(self):
            slot = self._fresh()
            if not slot["checked"]:
                try:
                    layer = self.current_layer
                    value, identity = self.local_shards[layer]
                    require(slot["input"] is value and original.tensor_identity(value) == identity, "Retained issuing input identity")
                    self.byte_checks_started += 1
                    ok = self.torch.equal(slot["output"].narrow(0, self.rank * self.layers[layer]["shard_bytes"],
                                                              self.layers[layer]["shard_bytes"]), value)
                    self.byte_checks_returned += 1
                    require(ok is True, "Own represented byte shard differs at promotion")
                    slot["checked"] = True
                except BaseException as error:
                    self.poison("represented_bytes", error)
                    raise

        def prefetch_next(self, comm_streams):
            self._fresh()
            require(self.current_slot["checked"], "Check promoted bytes before body/prefetch")
            if self.phase != "forward" or self.visit_index == 60:
                return
            layer = self.phase_order[self.visit_index]
            if any(slot["state"] == "READY" for slot in self.slots):
                return
            slot = self._issue(layer, True)
            try:
                caller = self.torch.cuda.current_stream(self.device)
                require(len(comm_streams) == 4 and all(stream != caller and stream != self.prefetch_stream for stream in comm_streams),
                        "Audited shared comm streams; never fence current body")
                for stream in comm_streams:
                    stream.wait_event(slot["ready"])
            except BaseException as error:
                self.poison("future_communicator_fence", error)
                raise

        def raw(self, spec, stem):
            self.validate(spec)  # Original raw descriptor validation always first.
            require(self._fresh()["checked"], "No raw consumption before byte readiness check")
            return super().raw(spec, stem)

        def prepared(self, spec, device):
            self.validate(spec)
            require(self._fresh()["checked"], "No native consumption before byte readiness check")
            return super().prepared(spec, device)

        def close(self):
            # Attempt independent required joins, retaining every failed resource.
            for stage, join in [("prefetch_stream", self.prefetch_stream.synchronize),
                                *[("consumer_stream", stream.synchronize) for stream in self.used_streams],
                                *[("ready_event", slot["ready"].synchronize) for slot in self.slots if slot["ready"] is not None]]:
                try:
                    self.close_sync_calls += 1
                    join()
                except BaseException as error:
                    self.poison(stage, error)
            for slot in self.slots:
                if slot["work"] is not None:
                    try:
                        with self.torch.cuda.stream(self.prefetch_stream):
                            require(slot["work"].wait() is not False, "Cleanup Work.wait failed")
                    except BaseException as error:
                        self.poison("cleanup_Work", error)
            require(not self.retention_required, "Required join failed; retain both buffers/input/Work/native views/private group")
            try:
                original.RawOwner.close(self)
            except BaseException as error:
                self.poison("native_owner_release", error)
                raise
            self.slots.clear()
            self.current_slot, self.layer_buffer, self.current_layer = None, None, None
            self.local_shards.clear()
            self.used_streams.clear()
            self.persistent_local_bytes = self.gather_bytes = 0
            self.slots_released = True

        def report(self, completed):
            return {"completed": bool(completed and self.slots_released and not self.cleanup_errors
                                      and len(self.issue_ledger) == 237 and len(self.visits) == 240
                                      and self.byte_checks_started == self.byte_checks_returned == 237
                                      and self.gather_calls_started == self.gather_calls_returned == 237),
                    "cleanup_errors": self.cleanup_errors, "slots_released": self.slots_released,
                    "retention_required": self.retention_required, "issue_ledger": self.issue_ledger,
                    "async_started": self.async_started, "async_returned": self.async_returned,
                    "Work_wait_started": self.Work_wait_started, "Work_wait_returned": self.Work_wait_returned,
                    "represented_byte_checks_started": self.byte_checks_started,
                    "represented_byte_checks_returned": self.byte_checks_returned, "slot_errors": self.slot_errors,
                    "shared_FSDP_streams_verified": self.shared_streams_verified,
                    "cap_bytes_per_rank": CAP, "forward_only": True, "performance_qualified": False}
    return TwoBufferOwner
