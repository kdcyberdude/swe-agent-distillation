"""Default-off parent-owned typed32K learner update/export/fresh restore."""
import importlib.util
import json
from pathlib import Path
import sys


def main():
    if '--phase' not in sys.argv[1:]:
        raise SystemExit('Default off; parent-owned learner phase required')
    path = Path(__file__).with_name('grpo-fullcycle-small-default-20261011-cycle-entry-v1.py')
    spec = importlib.util.spec_from_file_location('_small32K_cycle_entry', path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    entry.require(sys.argv.count('--packet') == 1, 'One exact parent packet required')
    packet_path = Path(sys.argv[sys.argv.index('--packet') + 1])
    entry.require(packet_path.is_absolute() and packet_path.stat().st_size <= 2**21, 'Bounded absolute parent packet required')
    packet = json.loads(packet_path.read_text())
    helper = entry.prepared(packet)
    _, learner = helper._typed_install(packet)
    learner.prepared().main()


if __name__ == '__main__':
    main()
