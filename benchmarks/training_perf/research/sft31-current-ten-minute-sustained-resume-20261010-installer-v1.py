"""Exact private source seams for the sustained cohort; no worker dispatch."""
import ast
import hashlib
from types import SimpleNamespace as NS

SELECTED_SHA = "cf3e42bef594938fd104645cf31c4993a28a2aea435dcdf9073bbbf36ea53746"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def change(source, seams):
    result = source
    for before, after in seams:
        require(result.count(before) == 1 and after not in result, "One exact new sustained-cohort seam")
        result = result.replace(before, after, 1)
    inverse = result
    for before, after in reversed(seams):
        require(inverse.count(after) == 1, "One sustained source inverse")
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, "Entire original source preserved outside owned seams")
    ast.parse(result)
    return result


def definition(source, name):
    nodes = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == name]
    require(len(nodes) == 1, "One exact pure source function")
    return ast.get_source_segment(source, nodes[0])


def pure(source, names, globals):
    namespace = dict(globals)
    for name in names:
        exec(compile(definition(source, name), "private_pure_route:" + name, "exec"), namespace)
    return NS(**namespace)


def assemble_current(sources):
    """Execute only exact stdlib string-transform functions from frozen sources."""
    require(hashlib.sha256(sources["selected"].encode()).hexdigest() == SELECTED_SHA, "Selected worker pin")
    row = pure(sources["row"], ("initializer_only_source",),
               {"ast": ast, "require": require, "BEFORE": "        policy, _ = factory.init_policy(policy, base)",
                "AFTER": "        policy, _ = _row_only_init_policy(factory, policy, base)"})
    raw = pure(sources["raw_entry"], ("routed", "training_source"), {"ast": ast, "require": require, "original": row})
    gpu = pure(sources["GPU_entry"], ("training_source",), {"base": raw, "original": row, "routed": raw.routed})
    binding = pure(sources["binding"], ("training_source",), {"ast": ast, "require": require})
    v4 = pure(sources["V4_entry"], ("training_source",),
              {"base": gpu, "routed": raw.routed, "load": lambda path, name: binding, "BINDING": "exact_binding"})
    return v4.training_source(sources["selected"], "candidate")


PRINT_STEP = ('        print(json.dumps({"event": "step", "rank": rank, "model": args.model,\n'
              '                          "repetition": repetition, "step_seconds": row["step_seconds"], "loss": sum(losses)}), flush=True)')
LOOP_SEAMS = (
    ("    for repetition in range(args.repeats + 1):", "    for repetition in _sustained_runtime.repetitions():"),
    ('        if repetition == 1:\n            _strict_training_step(',
     '        if repetition >= 1:\n            _strict_training_step('),
    ("        if repetition == 1:\n            measured_loop_start = start",
     "        if repetition == 1:\n            measured_loop_start = start\n"
     "            _sustained_begin(start, energy, uuids, rank)"),
    ('            if repetition == 1:\n                saved_gradients[f"parameter_{index}"] = g.detach().cpu().contiguous()',
     "            # This sustained cohort retains bounded terminal state only."),
    (PRINT_STEP, PRINT_STEP + "\n        _sustained_complete(repetition, row)"),
    ("    if varying:\n        for hook in hooks:\n            hook.remove()\n    if quality_fixture:",
     "    args.repeats = _sustained_runtime.completed_updates\n"
     "    if varying:\n        for hook in hooks:\n            hook.remove()\n    if quality_fixture:"),
    ('args.activation_storage == "gpu" and args.repeats == 1',
     'args.activation_storage == "gpu" and args.repeats == 512'),
    ('Private layer-shard GPU activation fit requires trajectory31b/gpu/repeats1',
     'Private sustained corpus cohort requires trajectory31b/gpu/maxupdates512'),
)


def loop_source(current):
    result = change(current, LOOP_SEAMS)
    # The future entry must also reject profiling/capture/held-out evaluation,
    # preserve original assignment and bind root-broadcast/BoardEnergy hooks.
    return result


def binding_source(source):
    phase_before = ('        require((repetition, batch) in ((0, 0), (1, 0)) and phase in ("forward", "backward")\n'
                    '                and len(self.phases) < 4\n'
                    '                and (repetition, phase) == ((0, "forward"), (0, "backward"), (1, "forward"), (1, "backward"))[len(self.phases)],\n'
                    '                "Original warm0/reset/productive Adam1 four phases only")')
    phase_after = ('        require(0 <= repetition <= 512 and phase in ("forward", "backward")\n'
                   '                and batch == (0 if repetition == 0 else (repetition - 1) % 6)\n'
                   '                and len(self.phases) < 1026\n'
                   '                and (repetition, phase) == (len(self.phases) // 2, ("forward", "backward")[len(self.phases) % 2]),\n'
                   '                "Original warmup then monotonic sustained corpus phases")')
    close_before = ('        if completed and (len(self.phases) != 4 or self.layer_calls != 240\n'
                    '                          or self.private_VJP_calls != 1400 or len(self.owner.visits) != 240\n'
                    '                          or self.owner.visit_index != 60):')
    close_after = ('        updates = _sustained_runtime.completed_updates\n'
                   '        if completed and (not 1 <= updates <= 512 or len(self.phases) != 2 * (updates + 1)\n'
                   '                          or self.layer_calls != 120 * (updates + 1)\n'
                   '                          or self.private_VJP_calls != 700 * (updates + 1)\n'
                   '                          or len(self.owner.visits) != 120 * (updates + 1)\n'
                   '                          or self.owner.gather_calls_returned != 119 + 118 * updates\n'
                   '                          or self.owner.gather_calls_started != self.owner.gather_calls_returned\n'
                   '                          or self.owner.visit_index != 60):')
    return change(source, ((phase_before, phase_after), (close_before, close_after),
        ('"actual_training_updates": 1 if completed else None',
         '"actual_training_updates": _sustained_runtime.completed_updates if completed else None')))


def strict_source(source):
    before = ('        require(not self.active and not self.closed and repetition == 1 and batch_index == 0 and targets == 417\n'
              '                and len(batch_sha) == len(initial_sha) == 64 and self.counts["warmup"] > 0,\n'
              '                "Original productive step only after completed warmup/reset/commoninitial220")')
    after = ('        require(not self.active and not self.closed and repetition == self.step["repetition"] + 1\n'
             '                and self.counts["warmup"] == 120,\n'
             '                "Monotonic productive steps after original warmup/reset/commoninitial220")\n'
             '        _sustained_runtime.marker(repetition, batch_index, batch_sha, initial_sha, targets)')
    return change(source, ((before, after),
        ('key = "productive" if self.step["repetition"] == 1 else "warmup"',
         'key = "productive" if self.step["repetition"] >= 1 else "warmup"')))


def dispatch_source(source):
    before = ('                    require(strict_record["strict_region_counts"] == {"warmup": 120, "productive": 720}\n'
              '                            and strict_record["complete_backward_calls"] == 420\n'
              '                            and strict_record["False5_complete_backward_returns"] == 420\n'
              '                            and strict_record["regions_restored_before_accumulation"] == 840,\n'
              '                            "Original60 layers/two query chunks, replica32 warmup/reset/sixupdate counts")')
    after = ('                    expected = _sustained_expected_counts(_sustained_runtime.completed_updates)\n'
             '                    require(strict_record["strict_region_counts"] == expected["strict_regions"]\n'
             '                            and strict_record["complete_backward_calls"] == expected["attention_backward_calls"]\n'
             '                            and strict_record["False5_complete_backward_returns"] == expected["False5_backward_returns"]\n'
             '                            and strict_record["regions_restored_before_accumulation"] == expected["regions_restored_before_accumulation"],\n'
             '                            "Original strict query-region counts for actual sustained updates")')
    return change(source, ((before, after),))


def entry_source(source):
    before = ('    require(ACTIVE and len(STRICT_SCOPES) == 1 and repetition == 1 and batch_index == 0 and targets == 417,\n'
              '            "Original first productive marker after existing adapter reset/digest guard")')
    after = ('    require(ACTIVE and len(STRICT_SCOPES) == 1,\n'
             '            "Original installed strict scope throughout sustained updates")\n'
             '    _sustained_runtime.marker(repetition, batch_index, batch_sha, initial_sha, targets)')
    count_before = ('                require(not completed or record["complete_backward_calls"] == record["False5_complete_backward_returns"] == 120,\n'
                    '                        "60 original attention layers times warmup plus one productive backward")')
    count_after = ('                require(not completed or record["complete_backward_calls"] == record["False5_complete_backward_returns"]\n'
                   '                        == 60 * (_sustained_runtime.completed_updates + 1),\n'
                   '                        "60 original attention layers times warmup plus actual productive updates")')
    return change(source, ((before, after), (count_before, count_after),
                          ('"training_updates_expected": 1,', '"training_updates_expected": _sustained_runtime.completed_updates,')))
