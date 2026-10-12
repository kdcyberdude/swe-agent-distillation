"""Default-off original update/Adam/export/restore with current authority binding."""
import importlib.util
from pathlib import Path
import sys


def main():
    if '--phase' not in sys.argv[1:]:
        raise SystemExit('Default off; original parent-owned learner phase only')
    path = Path(__file__).with_name('e2b-grpo-original-cycle-current-admission-prep-resume-20261011-helper-v1.py')
    spec = importlib.util.spec_from_file_location('_e2b_current_cycle_binding', path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.require(sys.argv.count('--packet') == 1, 'One parent runtime packet required')
    packet_path = Path(sys.argv[sys.argv.index('--packet')+1])
    helper.require(packet_path.is_absolute() and packet_path.stat().st_size <= 2**21, 'Bounded absolute parent packet required')
    packet = helper.json.loads(packet_path.read_text())
    _, learner = helper.install(packet)
    learner.prepared().main()


if __name__ == '__main__':
    main()
