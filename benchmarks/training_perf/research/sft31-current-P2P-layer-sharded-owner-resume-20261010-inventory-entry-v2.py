"""Private V1 route reuse with V2 primary/partial evidence ownership; default off."""
import importlib.util
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-layer-sharded-owner-resume-20261010-"
spec = importlib.util.spec_from_file_location("private_frozen_inventory_entry_V1", HERE / (PREFIX + "inventory-entry-v1.py"))
route = importlib.util.module_from_spec(spec); spec.loader.exec_module(route)
route.__file__ = str(Path(__file__).resolve())
route.ENTRY = Path(__file__).resolve()
route.PREP = HERE / (PREFIX + "inventory-preparation-v2.json")
route.AP = HERE / (PREFIX + "inventory-admitted-plan-v2.json")
route.OBSERVER = HERE / (PREFIX + "inventory-helper-v2.py")
require, ROOT, PREP, AP = route.require, route.ROOT, route.PREP, route.AP


def note(primary, secondary):
    try:
        primary.add_note("Scalar inventory secondary: " + repr(secondary)[:4096])
    except BaseException:
        pass


def retain(output, rank, record):
    path = output / f"layer-protocol-inventory-rank{rank}.json"
    route.write(path, record)
    require(path.stat().st_size <= 8 * 2**20, "Bounded8MiB scalar inventory per rank")
    return path


def raw_training_ready(policy):
    route.base.raw_training_ready(policy)
    require(route.INVENTORY is None and route.ACTIVE["training_ready"], "One V2 observer after original setup")
    helper = route.load(route.OBSERVER, "private_scalar_layer_protocol_inventory_V2")
    scope = route.ACTIVE["scope"]
    try:
        route.INVENTORY = helper.Inventory(policy, scope.owner, scope.binding.entries, route.ACTIVE["rank"])
    except BaseException as primary:
        record = getattr(primary, "_layer_protocol_inventory_partial_record", None)
        if record is not None:
            try:
                retain(route.ACTIVE["output"], route.ACTIVE["rank"], record)
            except BaseException as secondary:
                note(primary, secondary)
        raise


@contextmanager
def raw_route_context(native, output, rank, mode, plan):
    with route.base.raw_route_context(native, output, rank, mode, plan):
        completed, primary = False, None
        try:
            yield
            completed = True
        except BaseException as caught:
            primary = caught
            raise
        finally:
            try:
                if route.INVENTORY is not None:
                    observer, route.INVENTORY = route.INVENTORY, None
                    record = observer.close(completed)
                    retain(output, rank, record)
                    require(record["owned_methods_and_private_class_restored"]
                            and not record["live_frames_at_cleanup"] and not record["event_cap_reached"],
                            "V2 observer cleanup/ownership/event cap")
                else:
                    require(not completed, "Complete diagnostic needs actual observer evidence")
            except BaseException as secondary:
                if primary is None:
                    raise
                note(primary, secondary)


route.raw_training_ready, route.raw_route_context = raw_training_ready, raw_route_context
training_source, route_main_source, raw_outer_source = route.training_source, route.route_main_source, route.raw_outer_source
routed, admission, run, main = route.routed, route.admission, route.run, route.main
original = route.original

if __name__ == "__main__": main()
