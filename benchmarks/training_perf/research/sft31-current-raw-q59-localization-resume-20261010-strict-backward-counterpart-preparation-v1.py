"""Private strict-attention diagnostic; separate protected native/raw jobs."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import types

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-raw-q59-localization-resume-20261010-"
ENTRY = Path(__file__).resolve()
PREP = HERE / (PREFIX + "strict-backward-counterpart-preparation-v1.json")
HELPER = HERE / (PREFIX + "strict-backward-helper-v1.py")
ARM_MODES = {"native": "control", "raw": "candidate"}
ARM_AP = {arm: HERE / (PREFIX + "strict-backward-" + arm + "-admitted-plan-v1.json") for arm in ARM_MODES}
PREDECESSORS = {"native": HERE / (PREFIX + "native-fixture-preparation-v2.py"),
                "raw": HERE / (PREFIX + "raw-fixture-preparation-v1.py")}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_seams(arm):
    prior = "native-fixture" if arm == "native" else "raw-fixture"
    version = "v2" if arm == "native" else "v1"
    before = "PREP,AP=HERE/(PREFIX+'" + prior + "-preparation-" + version + ".json'),HERE/(PREFIX+'" + prior + "-admitted-plan-" + version + ".json')"
    after = "PREP,AP=HERE/(PREFIX+'strict-backward-counterpart-preparation-v1.json'),HERE/(PREFIX+'strict-backward-" + arm + "-admitted-plan-v1.json')"
    ordering = ("Single native control diagnostic; no raw paired capture or performance comparison." if arm == "native"
                else "Single raw candidate counterpart; earned native fixture reused, no performance comparison.")
    return ((before, after), (ordering, "Single strict-" + arm + " warmup/reset/update1; fresh matched observer cohort, diagnostic only."))


def effective_source(arm):
    source = PREDECESSORS[arm].read_text()
    for before, after in source_seams(arm):
        require(source.count(before) == 1, "One exact predecessor namespace/description seam")
        source = source.replace(before, after, 1)
    return source


def make_route(arm):
    prep = json.loads(PREP.read_text())
    require(arm in ARM_MODES and sha(PREDECESSORS[arm]) == prep["predecessors"][arm]["sha256"], "Frozen original single-arm route")
    route = types.ModuleType("strict_" + arm + "_original_q59_route")
    route.__file__ = str(ENTRY)
    exec(compile(effective_source(arm), str(ENTRY) + ":private_original_" + arm + "_route", "exec"), vars(route))
    original_read = route.read
    route.read = lambda path: prep["arms"][arm] if Path(path).resolve() == PREP else original_read(path)
    spec = importlib.util.spec_from_file_location("admitted_strict_v8_helper", HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    strict_scopes = []
    original_diagnostic, original_context = route.diagnostic_install, route.raw_route_context

    def ready(policy):
        route.prior.raw_training_ready(policy)
        require(not strict_scopes and route.prior.ACTIVE["mode"] == ARM_MODES[arm], "One strict installation after original init/preload")
        strict_scopes.append(helper.install(policy, route.prior.ACTIVE["rank"], ARM_MODES[arm], root_admitted=True))

    def diagnostic(policy, parameters, names, rank, output, repetition, batch_index, batch_sha, initial_sha, targets):
        require(len(strict_scopes) == 1, "Original warmup strict scope before reset observation")
        strict_scopes[0].set_step(repetition, batch_index, batch_sha, initial_sha, targets)
        return original_diagnostic(policy, parameters, names, rank, output, repetition, batch_index, batch_sha, initial_sha, targets)

    @contextmanager
    def context(native, output, rank, mode, plan):
        completed, primary = False, None
        try:
            with original_context(native, output, rank, mode, plan):
                yield
            completed = True
        except BaseException as error:
            primary = error
            raise
        finally:
            records, errors = [], []
            for scope in reversed(strict_scopes):
                try:
                    records.append(scope.finish(completed))
                except BaseException as secondary:
                    errors.append(route.failure(secondary))
            strict_scopes.clear()
            value = {"rank": rank, "mode": mode, "completed_original_update_export": completed,
                "strict_scopes": records, "cleanup_errors": errors,
                "all_owned_class_and_flags_restored": not errors and len(records) == 1,
                "primary_failure_retained": primary is not None,
                "qualification": {k: False for k in ("numerical", "pilot", "performance", "broader_quality", "hardware_limit")}}
            try:
                route.write(output / f"strict-attention-backward-rank{rank}.json", value)
            except BaseException as secondary:
                errors.append(route.failure(secondary))
            if errors and primary is None:
                raise RuntimeError("Strict helper cleanup failed: " + repr(errors))
    route.raw_training_ready = ready
    route.diagnostic_install = diagnostic
    route.raw_route_context = context
    return route


def arm_for(path):
    matches = [arm for arm, ap in ARM_AP.items() if Path(path).resolve() == ap]
    require(len(matches) == 1, "Exact separate native/raw strict AP namespace")
    return matches[0]


def admission(path):
    return make_route(arm_for(path)).admission(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--mode", choices=("control", "candidate"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan and args.output, "Actual root strict AP/output")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Strict diagnostic whole-process deadline")))
    signal.alarm(150 if args.mode else 210)
    try:
        arm = arm_for(args.plan)
        require(args.mode is None or args.mode == ARM_MODES[arm], "Protected strict ownership arm")
        route = make_route(arm)
        if args.mode:
            route.rank_run(args.output)
        else:
            route.controller_run(args.output)
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
