"""Six prespecified fresh TRAIN attempts; frozen neutral/raw capture and API projection."""
import os
from pathlib import Path
import sys
import long32k_summary_capture_runner_v3 as previous
BASE_URL=previous.BASE_URL
ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/'grpo_workstation_lab'
GROUP=LAB/'experiments/LONG32KTRAINK6COLLECT1/group'
SEEDS=tuple(range(2026100310,2026100316))


def bind(argv):
    def option(name):
        if argv.count(name)!=1 or argv.index(name)+1>=len(argv):raise ValueError('Exact option required: '+name)
        return argv[argv.index(name)+1]
    seed=int(option('--seed'))
    if seed not in SEEDS:raise ValueError('Prespecified TRAIN seed required')
    index=SEEDS.index(seed)
    if Path(option('--output-dir')).resolve()!=GROUP/('attempt_%02d_seed_%d'%(index,seed)):
        raise ValueError('Fresh independent attempt namespace required')
    expected={'--model':previous.previous.previous.frozen.controls.MODEL,'--instance':'rich_4070',
        '--base-url':BASE_URL,'--context':'32768','--history-mode':'summary','--max-steps':'128',
        '--max-output-tokens':'2048','--compaction-threshold':'24576','--summary-max-tokens':'2048',
        '--temperature':'1','--top-p':'1','--tool-timeout-seconds':'60',
        '--served-model-alias':previous.previous.previous.frozen.controls.MODEL,
        '--summary-model-alias':previous.previous.previous.frozen.controls.MODEL}
    if any(option(key)!=value for key,value in expected.items()):raise ValueError('Prespecified neutral TRAIN controls differ')
    if '--capture-training-data' not in argv or '--force' in argv or '--force-resume' in argv:
        raise ValueError('Fresh complete raw capture required')
    if '--policy-version' in argv and option('--policy-version')!='base':raise ValueError('Frozen base-only policy required')
    if os.environ.get('GRPO_LAB_K6_EXPECTED_BASE_URL')!=BASE_URL:raise ValueError('Original actor endpoint required')
    previous.previous.previous.frozen.capture2.EXPECTED_SERVICE_URL=BASE_URL


def main():
    bind(sys.argv)
    previous.previous.previous.frozen.capture3.install_competition_context=previous.install_competition_context
    previous.previous.previous.frozen.main()


if __name__=='__main__':main()
