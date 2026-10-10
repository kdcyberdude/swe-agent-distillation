"""Reuse exact bounded controller source with only NEW V2 private entry path."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-layer-sharded-owner-resume-20261010-"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


baseline = load(HERE / (PREFIX + "inventory-controller-v1.py"), "private_inventory_controller_V1")
worker = load(HERE / (PREFIX + "inventory-entry-v2.py"), "private_inventory_entry_V2")
baseline.__file__ = str(Path(__file__).resolve())
baseline.worker = worker
baseline.PREP, baseline.AP = worker.PREP, worker.AP
baseline.SEAMS = tuple((before, after.replace("inventory-entry-v1.py", "inventory-entry-v2.py"))
                       for before, after in baseline.SEAMS)
ROOT, PREP, AP, require = worker.ROOT, worker.PREP, worker.AP, worker.require
controller_source, run, main = baseline.controller_source, baseline.run, baseline.main

if __name__ == "__main__": main()
