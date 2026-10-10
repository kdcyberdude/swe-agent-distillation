"""Source-only continuous composition checks; metadata fakes allocate no arrays.

The parent proof runner supplies Runtime and retains any final receipt. This
module never reads checkpoint, corpus, reference, archive, or tensor payloads.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-"
P2 = "sft31-current-P2P-two-buffer-prefetch-resume-20261010-"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_worker():
    return load(HERE / (PREFIX + "worker-v1.py"), "source_only_combined_continuous_worker")


def reject(function):
    try:
        function()
    except ValueError:
        return
    raise AssertionError("Invalid metadata lifecycle was accepted")


def metadata_ledger():
    # Every shape is synthetic. A Vector holds shape/stride/pointer integers;
    # these byte totals exercise actual layout/setup guards without allocation.
    path = "/metadata-only/never-read-checkpoint.safetensors"
    layouts = {}
    for layer in range(60):
        count = 7 if layer < 50 else 6
        units = 260736 if layer == 0 else 237956 + int(layer <= 20)
        for item in range(count):
            width = 1 if item < count - 1 else units - count + 1
            stem = f"model.language_model.layers.{layer}.metadata_{item}"
            layouts[stem] = {"shape": [64, 32 * width]}
    return {"checkpoint_identity": {"path": path, "stat": [0, 0, 0, 0]}, "layouts": layouts}


def prove_p2(worker, runtime):
    fake = load(HERE / (P2 + "proof-v1.py"), "frozen_metadata_only_P2_fakes")
    original = load(HERE / "sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py",
                    "exact_source_only_raw_owner")
    binding = worker.build_binding(runtime)
    candidate = binding.continuous_owner
    namespace = binding.make_scope_module.__globals__
    assert namespace["load"](worker.OWNER, "source_only_owner_alias") is candidate
    assert namespace["LayerProtocol"] is binding.LayerProtocol
    assert namespace["_sustained_runtime"] is runtime
    assert candidate.owner_class.__globals__["_sustained_runtime"] is runtime
    ledger = metadata_ledger()
    owner, torch, dist, native, policy, entries, function, specs, _ = fake.fixture(candidate, original, ledger)
    binding_plan = {**runtime.plan["layer_sharded_binding"], "root_admitted": True, "source_review_passed": True}
    plan = {**runtime.plan, "phase": "CPU_descriptor_only", "checkpoint_identity": ledger["checkpoint_identity"],
            "raw_resident": {"cap_bytes_per_rank": candidate.CAP},
            "two_buffer_prefetch": {"raw_cap_bytes_per_rank": candidate.CAP}}
    module = binding.make_scope_module(dist, binding_plan)
    Scope = module["RawTrainingScope"]
    scope = Scope(native, HERE, 0, plan)
    scope.owner, scope.binding, scope.policy = owner, NS(entries=entries), policy
    originals = [layer.forward for layer in policy.text_model.layers]
    backward = function.__dict__["backward"]
    scope.preload_all_raw()
    generation = owner.generation
    per_layer = {layer: [spec for spec in specs.values() if spec["layer"] == layer] for layer in range(60)}
    snapshots = {}
    expected_order = []
    for repetition in range(7):
        batch = 0 if repetition == 0 else repetition - 1
        for phase in ("forward", "backward"):
            previous = owner.current_slot
            previous_epoch = None if previous is None else previous["epoch"]
            scope.protocol.phase(phase, repetition, batch)
            serial = 2 * repetition + (1 if phase == "forward" else 2)
            assert owner.phase_serial == serial and owner.generation == generation
            order = range(60) if phase == "forward" else range(59, -1, -1)
            for layer in order:
                start = len(torch.cuda.log)
                policy.text_model.layers[layer].forward(None)
                owner._fresh()
                if layer == (0 if phase == "forward" else 59) and previous is not None:
                    assert owner.current_slot is previous and previous["epoch"] == previous_epoch
                    assert previous["key"] == owner._key(layer, 0, previous)
                if phase == "forward" and layer < 59:
                    segment = torch.cuda.log[start:]
                    recorded = max(index for index, event in enumerate(segment) if event == ("record", "prefetch"))
                    assert not any(event[:2] == ("wait_event", "caller") for event in segment[recorded + 1:])
                for spec in per_layer[layer]:
                    q, scales = owner.raw(spec, spec["stem"])
                    assert q.shape == (spec["shape"][0], spec["shape"][1] // 8)
                    assert scales.shape == (spec["shape"][0], spec["shape"][1] // 32)
                if phase == "backward":
                    for _ in range(12 if layer < 40 else 11):
                        assert function.backward(NS(spec=per_layer[layer][0], needs_input_grad=(False,)), None) == (None, None)
            assert owner.visit_index == 60 and not any(slot["state"] == "READY" for slot in owner.slots)
            gathered = range(60) if serial == 1 else range(1, 60) if phase == "forward" else range(58, -1, -1)
            expected_order.extend((serial, phase, layer) for layer in gathered)
        if repetition:
            runtime.completed_updates = repetition
        assert len(owner.issue_ledger) == 119 + 118 * repetition
        assert len(owner.visits) == 120 * (repetition + 1)
        assert owner.async_started == owner.async_returned == 59 * (repetition + 1)
        assert [slot["epoch"] for slot in owner.slots] == [89 + 88 * repetition, 30 * (repetition + 1)]
        if repetition in (3, 6):
            snapshots[repetition] = dict(issues=len(owner.issue_ledger), visits=len(owner.visits),
                phase_serial=owner.phase_serial, slot_epochs=[slot["epoch"] for slot in owner.slots])
    rows = owner.issue_ledger
    assert [(row["phase_serial"], row["phase"], row["layer"]) for row in rows] == expected_order
    assert len(rows) == len(dist.calls) == owner.gather_calls_started == owner.gather_calls_returned == 827
    assert owner.byte_checks_started == owner.byte_checks_returned == 827
    assert owner.Work_wait_started == owner.Work_wait_returned == 413
    assert scope.protocol.private_VJP_calls == 4900 and scope.protocol.layer_calls == 840
    assert all(row["async"] == (row["phase"] == "forward" and row["layer"] > 0) for row in rows)
    for slot in range(2):
        epochs = [row["slot_epoch"] for row in rows if row["slot"] == slot]
        assert epochs == list(range(1, len(epochs) + 1))
    assert owner.raw_peak_bytes == worker.CAP
    reject(lambda: scope.protocol.phase("backward", 7, 0))
    reject(lambda: scope.protocol.phase("forward", 7, 1))
    owner.visit_index = 59
    reject(lambda: owner.begin_phase("forward"))
    owner.visit_index = 60
    slot, key = owner.current_slot, owner.current_slot["key"]
    for index in range(len(key)):
        stale = list(key)
        stale[index] = "forward" if index == 2 else stale[index] + 1
        slot["key"] = tuple(stale)
        reject(owner._fresh)
        slot["key"] = key
    free = next(other for other in owner.slots if other is not slot)
    free["state"] = "CURRENT"
    reject(lambda: owner._issue(1, False))
    free["state"] = "FREE"
    class AtLimit:
        def __len__(self): return 119 + 118 * 512
    owner.issue_ledger = AtLimit()
    reject(lambda: owner._issue(1, False))
    owner.issue_ledger = rows
    scope.completed = True
    scope.close()
    report = scope.stats["two_buffer_prefetch"]
    assert report["completed"] and report["slots_released"] and not report["retention_required"]
    assert scope.stats["layer_protocol"]["methods_and_private_class_restored"]
    assert owner.generation == generation + 1 and not owner.slots and not owner.local_shards
    assert function.__dict__["backward"] is backward
    assert all(layer.forward == prior for layer, prior in zip(policy.text_model.layers, originals))
    assert len(dist.destroyed) == 1 and owner.report(True)["completed"]
    last = rows.pop()
    assert not owner.report(True)["completed"]
    rows.append(last)
    rows.append(dict(last))
    assert not owner.report(True)["completed"]
    rows.pop()
    assert owner.report(True)["completed"]
    primary = RuntimeError("metadata body primary")
    def writer(*args): raise RuntimeError("metadata receipt secondary")
    try:
        with module["route_context"](native, HERE, 0, "candidate", plan, writer) as empty:
            def fail_close(): raise RuntimeError("metadata cleanup secondary")
            empty.close = fail_close
            raise primary
    except RuntimeError as observed:
        assert observed is primary
        assert [item["stage"] for item in observed._layer_shard_secondary_errors] == ["cleanup", "receipt"]
    else:
        raise AssertionError("Metadata primary was lost")
    return dict(passed=True, phases=14, visits=840, issues=827, async_gathers=413,
        private_VJP_calls=4900, checkpoints=snapshots, terminal_slot_epochs=[617, 210],
        factory_callable_namespaces_bound=True, stale_keys_and_phase_order_rejected=True,
        no_busy_slot_overwrite=True, hard_512_issue_bound_rejected=True,
        incomplete_and_extra_report_rejected=True, owned_methods_aliases_slots_group_restored=True,
        primary_cleanup_receipt_failures_retained=True,
        scope="Actual private factory/protocol/owner with synthetic metadata only; no arrays, kernels, collectives or numerical qualification")


def fake_gf_owner(installer, worker):
    class Registry(dict):
        def register(self, name, value): self[name] = value
    owner = installer.Owner.__new__(installer.Owner)
    original, private, backward = (lambda *args: None for _ in range(3))
    owner.native = NS(NAME="metadata-centered", _ReleasedInputsBackward=NS(backward=backward))
    owner.original, owner.native_backward = original, backward
    owner.private = NS(tiled_attention_forward=private)
    owner.registry = Registry({owner.native.NAME: private})
    owner.torch = NS(are_deterministic_algorithms_enabled=lambda: False,
        is_deterministic_algorithms_warn_only_enabled=lambda: False,
        backends=NS(cuda=NS(matmul=NS(allow_tf32=False, allow_bf16_reduced_precision_reduction=False,
                                     allow_fp16_reduced_precision_reduction=False))),
        utils=NS(deterministic=NS(fill_uninitialized_memory=True)))
    counts = worker.counts(6)
    owner.core = NS(ledger={key: counts[key] for key in ("forward_mm", "backward_mm", "FP32_output_mm",
        "BF16_input_mm", "analytic_one_key_rows", "KV_group_adds", "outer_KV_adds")},
        packing_ledger=dict(forward_pack_calls=counts["forward_pack_calls"],
            backward_pack_calls=counts["backward_pack_calls"], forward_packed_elements=0, backward_packed_elements=0),
        fused_ledger=dict(launches=counts["fused_launches"], elements=0),
        fill_ledger=dict(entries=counts["manual_regions"], completed=counts["manual_regions"],
            restored=counts["manual_regions"], incoming=[True] * counts["manual_regions"], secondary_errors=[]))
    owner.rank, owner.mode, owner.step, owner.batch = 0, "candidate", 0, None
    owner.active, owner.closed, owner.attempted = None, False, True
    owner.incoming_fill, owner.restored, owner.secondary_errors = True, counts["manual_regions"], []
    owner.maximum_logical_saved_QKV_bytes = 0
    owner.calls = {0: {"forward": {"local": 100, "global": 20}, "backward": {"local": 50, "global": 10}}}
    return owner


def prove_gf(worker, runtime):
    runtime = worker.Runtime(runtime.plan)
    installer = worker.build_attention_installer(runtime)
    owner = fake_gf_owner(installer, worker)
    initial = "a" * 64
    expected = owner.calls[0]
    for repetition in range(1, 7):
        batch = runtime.batches[repetition - 1]
        if repetition == 3:
            reject(lambda: owner.set_step(4, 3, batch["sha256"], initial, batch["global_target_tokens"]))
            reject(lambda: owner.set_step(3, 0, batch["sha256"], initial, batch["global_target_tokens"]))
            reject(lambda: owner.set_step(3, 2, batch["sha256"], initial, batch["global_target_tokens"] + 1))
            reject(lambda: owner.set_step(3, 2, batch["sha256"], "b" * 64, batch["global_target_tokens"]))
        owner.set_step(repetition, repetition - 1, batch["sha256"], initial, batch["global_target_tokens"])
        assert owner.step == repetition and owner.calls[repetition] != expected
        owner.calls[repetition] = {phase: dict(counts) for phase, counts in expected.items()}
        runtime.completed_updates = repetition
    record = owner.finish(True)
    assert record["completed"] and record["registry_restored"] and record["native_class_unchanged"]
    assert record["regions_restored"] == 1260 and record["manual_mm_ledger"]["BF16_input_mm"] == 225120
    assert record["packing_ledger"]["forward_pack_calls"] == record["packing_ledger"]["backward_pack_calls"] == 23520
    assert record["fused_ledger"]["launches"] == 11760 and record["final_fill"] is True
    reject(lambda: owner.set_step(7, 0, runtime.batches[0]["sha256"], initial, runtime.batches[0]["global_target_tokens"]))
    for failure in ("restored", "secondary", "policy"):
        partial = fake_gf_owner(installer, worker)
        if failure == "restored": partial.core.fill_ledger["restored"] -= 1
        if failure == "secondary": partial.core.fill_ledger["secondary_errors"].append(dict(type="RuntimeError", message="metadata fill failure"))
        if failure == "policy": partial.torch.utils.deterministic.fill_uninitialized_memory = False
        reject(lambda: partial.finish(False))
        assert partial.closed and partial.cleanup_record["registry_restored"]
        assert "packing_ledger" in partial.cleanup_record and "fill_ledger" in partial.cleanup_record
        assert partial.cleanup_record["cleanup_errors"][-1]["stage"] == "generic_pack_count_contract"
    failed = fake_gf_owner(installer, worker)
    failed.step, failed.calls = 6, {step: expected for step in range(7)}
    failed.core.ledger["forward_mm"] -= 1
    failed.core.fill_ledger["secondary_errors"].append(dict(type="RuntimeError", message="metadata fill secondary"))
    parent = installer.Owner.__mro__[1]
    original_finish, primaries = parent.finish, []
    def retain_actual_primary(self, completed):
        try: return original_finish(self, completed)
        except BaseException as error:
            primaries.append(error)
            raise
    parent.finish = retain_actual_primary
    try:
        try:
            failed.finish(True)
        except ValueError as observed:
            assert observed is primaries[0]
            assert observed._layer_shard_secondary_errors[0]["stage"] == "generic_pack_count_contract"
        else:
            raise AssertionError("GF manual/fill cleanup failure was accepted")
    finally:
        parent.finish = original_finish
    assert failed.cleanup_record["registry_restored"] and "packing_ledger" in failed.cleanup_record
    assert [error["stage"] for error in failed.cleanup_record["cleanup_errors"]] == ["manual_count_contract", "generic_pack_count_contract"]
    return dict(passed=True, continuous_marker_order_1_through_6=True, Adam3_invalid_markers_rejected=True,
        Adam6_counts_and_registry_close=True, closed_marker_rejected=True,
        partial_fill_restoration_secondary_and_policy_errors_retained=True,
        superclass_failure_keeps_GF_ledgers_and_primary=True,
        scope="Actual private GF Owner marker/finish methods with metadata stubs; no create(), arithmetic, tensors or numerical qualification")


def prove_loop(worker, plan):
    runtime = worker.Runtime(plan)
    runtime.rank = 0
    clock = NS(value=1000000000)
    prior_time = worker.tp.time
    worker.tp.time = NS(perf_counter_ns=lambda: clock.value, time_ns=lambda: clock.value + 10**15)
    def broadcast(values):
        runtime.control_broadcasts += 1
        return values
    runtime.broadcast = broadcast
    try:
        repetitions = runtime.repetitions()
        assert next(repetitions) == 0
        runtime.complete(0, {'optimizer_step': 1})
        runtime.begin({}, None, plan['GPU_UUIDs'], 0)
        elapsed = [10, 20, 30, 40, 50, 60] if plan['sustained_runtime']['mode'] == 'integration' else [100, 200, 300, 400, 500, 600]
        for step, seconds in enumerate(elapsed, 1):
            assert next(repetitions) == step
            batch = plan['original_corpus']['batches'][step - 1]
            runtime.marker(step, step - 1, batch['sha256'], 'a' * 64, batch['global_target_tokens'])
            clock.value = runtime.start_ns + seconds * 10**9
            runtime.complete(step, dict(optimizer_step=step, repetition=step, batch_index=step - 1,
                profiled=False, batch_sha256=batch['sha256'], global_input_tokens=batch['global_input_tokens'],
                global_target_tokens=batch['global_target_tokens'], useful_model_training_flops_estimate=1000))
        assert list(repetitions) == [] and runtime.completed_updates == 6 and runtime.done
        report = runtime.report()
        assert report['updates'] == 6 and report['controls'] == 7 and len(runtime.rows) == 6
        assert report['combined_counts'] == worker.counts(6)
        assert report['end']['seconds'] == elapsed[-1]
        reject(lambda: runtime.complete(7, runtime.rows[-1]))
        return dict(passed=True, yielded_steps=[0, 1, 2, 3, 4, 5, 6], productive_rows=6,
            controls=7, terminal_seconds=report['end']['seconds'], next_step_and_duplicate_rejected=True,
            scope='Actual inherited loop/completion/report with explicit scalar clock/control stubs; no distributed execution')
    finally:
        worker.tp.time = prior_time


def prove_receipt(controller, plan):
    from copy import deepcopy
    worker = controller.worker
    c = worker.counts(6)
    files, reports, writes = {}, [], []
    for rank in range(6):
        observed = [dict(optimizer_step=1)]
        for step, batch in enumerate(plan['original_corpus']['batches'], 1):
            observed.append(dict(optimizer_step=step, repetition=step, batch_index=step - 1,
                batch_sha256=batch['sha256'], useful_model_training_flops_estimate=1000))
        reports.append(dict(rows=observed, sustained=dict(updates=6, controls=7, combined_counts=c)))
        p2 = dict(completed=True, cleanup_errors=[], slots_released=True, retention_required=False,
            issue_ledger=[dict(ordinal=index) for index in range(827)], async_started=413, async_returned=413,
            Work_wait_started=413, Work_wait_returned=413, represented_byte_checks_started=827,
            represented_byte_checks_returned=827, slot_errors=0, shared_FSDP_streams_verified=True,
            forward_only=True, cap_bytes_per_rank=worker.CAP)
        protocol = dict(private_VJP_calls=4900, layer_forward_recompute_calls=840,
            phases=[[step, phase] for step in range(7) for phase in ('forward', 'backward')],
            new_device_synchronizations_started=1654, new_device_synchronizations_returned=1654,
            FSDP_Work_waits_started=0, FSDP_Work_waits_returned=0, cleanup_errors=[],
            methods_and_private_class_restored=True, prepared_alias_subclass_guard_bound_at_install=True)
        files[f'raw-resident-route-rank{rank}.json'] = dict(rank=rank, completed=True,
            primary_failure_retained=False, actual_training_updates=6,
            stats=dict(two_buffer_prefetch=p2, layer_protocol=protocol, owned_raw_released=True,
                raw_peak_bytes=worker.CAP, raw_gathers_started=827, raw_gathers_returned=827, owner_layer_visits=840))
        lengths = [plan['original_corpus']['batches'][0]['per_rank'][rank]['input_tokens']] + [batch['per_rank'][rank]['input_tokens'] for batch in plan['original_corpus']['batches']]
        volume = sum(controller.packed_volume(length) for length in lengths)
        scope = dict(completed=True, manual_calls={str(step): dict(forward={'local':100, 'global':20},
            backward={'local':50, 'global':10}) for step in range(7)}, regions_restored=1260,
            registry_restored=True, native_class_unchanged=True, no_P_retention=True, cleanup_errors=[],
            secondary_errors=[], manual_mm_ledger={key: c[key] for key in ('forward_mm', 'backward_mm',
                'FP32_output_mm', 'BF16_input_mm', 'analytic_one_key_rows', 'KV_group_adds', 'outer_KV_adds')},
            packing_ledger=dict(forward_pack_calls=23520, backward_pack_calls=23520,
                forward_packed_elements=volume, backward_packed_elements=volume),
            fused_ledger=dict(launches=11760, elements=volume // 2), incoming_fill=True, final_fill=True,
            fill_ledger=dict(entries=1260, completed=1260, restored=1260, incoming=[True] * 1260, secondary_errors=[]))
        files[f'centered-attention-update1-backward-rank{rank}.json'] = dict(rank=rank,
            training_updates_expected=6, completed_update1_export=True, all_owned_class_and_flags_restored=True,
            primary_failure_retained=False, cleanup_errors=[], manual_attention_scopes=[scope])
    files['result.json'] = dict(per_rank=reports, measured_loop=dict(updates=6, seconds=60,
        useful_model_training_flops_estimate_total=36000, estimated_mfu_pct_of_nominal_dense_bf16=100 * 36000 / 60 / 1124100000000000,
        board_energy=dict(seconds=60)))
    original_read, original_write = worker.read, worker.write
    worker.read, worker.write = lambda path: files[Path(path).name], lambda path, row: writes.append(row)
    try:
        controller.verify_combined(HERE, plan)
        assert writes[-1]['passed'] and writes[-1]['finite_Adam_terminal_held']
        cases = [
            ('raw-resident-route-rank2.json', ('stats', 'two_buffer_prefetch', 'represented_byte_checks_returned'), 826),
            ('raw-resident-route-rank5.json', ('stats', 'two_buffer_prefetch', 'slots_released'), False),
            ('centered-attention-update1-backward-rank3.json', ('manual_attention_scopes', 0, 'fill_ledger', 'restored'), 1259),
            ('centered-attention-update1-backward-rank5.json', ('manual_attention_scopes', 0, 'packing_ledger', 'forward_packed_elements'), 1),
            ('centered-attention-update1-backward-rank1.json', ('manual_attention_scopes', 0, 'registry_restored'), False),
            ('result.json', ('per_rank', 4, 'rows', 6, 'optimizer_step'), 5),
            ('result.json', ('measured_loop', 'useful_model_training_flops_estimate_total'), 35000)]
        for filename, keys, value in cases:
            saved = deepcopy(files[filename]); target = files[filename]
            for key in keys[:-1]: target = target[key]
            target[keys[-1]] = value
            reject(lambda: controller.verify_combined(HERE, plan))
            files[filename] = saved
        return dict(passed=True, incorrect_receipts_rejected=len(cases), actual_validator_callable=True,
            finite_payload_closure_held=True, scope='Actual controller validator with scalar receipts only')
    finally:
        worker.read, worker.write = original_read, original_write


def main():
    import argparse
    import hashlib
    import inspect
    import json
    import os
    import resource
    import sys
    import time
    parser = argparse.ArgumentParser(); parser.add_argument('--proof', action='store_true'); args = parser.parse_args()
    if not args.proof: print('{"default_off":true,"framework_GPU_calls":0}'); return
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (55, 55))
    assert os.sched_getaffinity(0) == {43} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(key) == '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    opened = {}
    def audit(event, values):
        if event != 'open' or not isinstance(values[0], (str, bytes)): return
        path = Path(values[0])
        if not path.is_file(): return
        mode = values[1]
        if isinstance(mode, str) and any(flag in mode for flag in ('w', 'a', '+')): return
        assert path.suffix in ('.py', '.pyc', '.json', '.md'), 'Source/metadata-only read: ' + str(path)
        opened[str(path)] = opened.get(str(path), 0) + path.stat().st_size
        assert sum(opened.values()) <= 20 * 1024**2, 'Bounded source/metadata proof budget'
    sys.addaudithook(audit)
    started = time.perf_counter()
    worker = load_worker()
    prepare = load(HERE / (PREFIX + 'prepare-v1.py'), 'source_only_prepared_contract')
    controller = load(HERE / (PREFIX + 'controller-v1.py'), 'source_only_controller_contract')
    plan = prepare.build('integration')
    p2 = prove_p2(worker, worker.Runtime(plan))
    gf = prove_gf(worker, worker.Runtime(plan))
    receipts = prove_receipt(controller, plan)
    gates = {'CPU43_empty_CVD_math1_4GiB_60s': True, 'P2_actual_Adam3_Adam6_owner_and_report_cutoff': p2['passed'],
             'GF_actual_Adam3_Adam6_counts_and_partial_cleanup_primary': gf['passed'],
             'Actual_controller_rejects_wrong_counts_slots_fill_volume_registry_Adam6_and_work': receipts['passed']}
    simulations = {}
    for mode in ('integration', 'sustained'):
        current = plan if mode == 'integration' else prepare.build(mode)
        route = worker.build_route(current, HERE / 'NEVER_CREATED_SOURCE_ONLY_OUTPUT')
        assert route.run.__globals__ is route.namespace and route.namespace['queued_leases'].__globals__ is route.namespace
        assert route.namespace['AP'] is worker.AP and route.namespace['PREP'] is worker.PREP
        assert inspect.unwrap(route.route.raw_route_context).__globals__['_sustained_runtime'] is route.runtime
        assert route.route.strict_training_step.__globals__['_sustained_runtime'] is route.runtime
        assert route.binding.LayerProtocol.phase.__globals__['_sustained_runtime'] is route.runtime
        assert route.dispatch.Owner.set_step.__globals__['_sustained_runtime'] is route.runtime
        assert route.dispatch.Owner.finish.__globals__['_sustained_runtime'] is route.runtime
        assert route.dispatch.baseline.install.__globals__['Owner'] is route.dispatch.Owner
        assert route.binding.make_scope_module.__globals__['load'](worker.OWNER, 'actual_selected_owner') is route.binding.continuous_owner
        assert route.route.load(worker.INSTALLER, 'actual_selected_GF') is route.dispatch
        assert route.route.worker.BINDING == worker.BINDING and route.route.worker.base.STRICT_HELPER == worker.INSTALLER
        tensor_source = route.route.training_source(Path(current['selected_worker_snapshot']).read_text(), 'candidate')
        assert hashlib.sha256(tensor_source.encode()).hexdigest() == 'c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
        assert 'reset = not args.trajectory or repetition <= 1' in tensor_source
        assert 'for repetition in _sustained_runtime.repetitions():' in tensor_source
        assert 'args.repeats = _sustained_runtime.completed_updates' in tensor_source
        rendered = controller.controller_source(current)
        assert PREFIX + 'worker-v1.py' in rendered and 'verify_combined(active, plan)' in rendered
        assert "'productive_Adam_updates':actual_updates_passes - 1" in rendered
        assert current['default_off'] and not current['dispatch_allowed'] and current['endpoint_updates'] == {'candidate': 512}
        assert current['raw_resident']['cap_bytes_per_rank'] == 3346366464
        assert current['budget']['queue_seconds'] == (300 if mode == 'integration' else 1000)
        simulations[mode] = prove_loop(worker, current)
        gates[mode + '_actual_callable_namespace_tensor_inverse_and_default_off_contract'] = True
        gates[mode + '_actual_loop_steps_controls_terminal_report_cutoff'] = simulations[mode]['passed']
    reused = prepare.ref(HERE / (worker.TP + 'proof-integration-v3.json'))
    assert reused['sha256'] == 'd53d1ff1cca99a644df615791e3affaa8fecf653c4bf9b3afa8f23c2413189f4'
    legacy = worker.read(reused['path'])
    assert legacy['passed'] and legacy['reused_checks'] == 75
    gates['Frozen_75_TP_checks_and_original_28_structured_prerequisites_reused_no_replay'] = True
    assert not any(name == 'torch' or name.startswith(('torch.', 'triton', 'numpy')) for name in sys.modules)
    gates['No_framework_GPU_admission_queue_payload_archive_execution'] = True
    paths = [Path(__file__), worker.ENTRY, HERE / (PREFIX + 'controller-v1.py'), HERE / (PREFIX + 'prepare-v1.py'),
        HERE / (PREFIX + 'guide-v1.md'), worker.INSTALLER, worker.CENTERED, worker.BINDING, worker.OWNER,
        HERE / (worker.GF + 'candidate-v1.py'), HERE / (worker.CB + 'worker-v1.py'),
        HERE / (worker.CB + 'controller-v1.py'), HERE / (worker.TP + 'worker-v3.py'),
        HERE / (worker.TP + 'installer-v1.py'), HERE / (worker.TP + 'candidate-v1.py'),
        worker.BINDING1, worker.BINDING2, worker.MLP_INSTALLER]
    pins = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    receipt = dict(schema='continuous_combined_source_contract_proof_v1', passed=all(gates.values()),
        gates=gates, checks=len(gates), source_only=True, framework_imports=0, GPU_calls=0,
        actual_admission_executed=False, tensor_payload_reads=0, source_archives_read=0,
        elapsed_seconds=time.perf_counter() - started, max_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        source_metadata_open_bytes_upper_bound=sum(opened.values()), reviewed_source_sha256=pins,
        reused_proof=reused, reused_TP_checks=75, original_structured_prerequisite_checks=28,
        rendered_training_source_sha256='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e',
        P2=p2, GF=gf, receipts=receipts, simulations=simulations, combined_actual_prerequisites=prepare.ACTUAL,
        qualification={key: False for key in ('numerical', 'pilot', 'broader_quality', 'performance', 'sustained_MFU', 'hardware_limit', 'time_to_equivalent_quality')})
    worker.write(HERE / (PREFIX + 'proof-v1.json'), receipt)
    print(json.dumps(dict(passed=receipt['passed'], checks=receipt['checks'], elapsed_seconds=receipt['elapsed_seconds'], source_metadata_open_bytes_upper_bound=receipt['source_metadata_open_bytes_upper_bound'])))


if __name__ == '__main__': main()
