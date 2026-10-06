"""Fresh128-step binding; unchanged frozen baseline capture and compaction math."""
import sys
from pathlib import Path
from types import FunctionType
sys.path.insert(0,str(Path(__file__).resolve().parent))
import long32k_summary_capture_runner_v1 as previous

BASE_URL=previous.BASE_URL
RUN=Path(__file__).resolve().parents[1]/'experiments/LONG32KSUMMARYEPISODE2/base/attempt_01_seed_2026100302'
if previous.bind.__code__.co_consts.count('64')!=1:
    raise ValueError('Frozen64-step capture shape changed')
_bound=FunctionType(previous.bind.__code__.replace(co_consts=tuple(
    '128' if value=='64' else value for value in previous.bind.__code__.co_consts)),previous.__dict__)


def bind(argv):
    if argv.count('--output-dir')!=1 or argv.index('--output-dir')+1>=len(argv):
        raise ValueError('Exact fresh episode output required')
    if Path(argv[argv.index('--output-dir')+1]).resolve()!=RUN:
        raise ValueError('Fresh episode2 attempt required')
    _bound(argv)


def main():
    bind(sys.argv)
    previous.frozen.main()


if __name__=='__main__':main()
