"""Queue entry for the retained CPU native-draw reconstruction."""
from pathlib import Path
import runpy

if __name__ == '__main__':
    script = Path(__file__).resolve().parents[1] / 'inference_records/performance/e2b_qat_20261017/preparation/sampling_replay_v469/replay_v470.py'
    runpy.run_path(str(script), run_name='__main__')
