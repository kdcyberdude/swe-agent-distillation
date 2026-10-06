"""Prespecified24-step engineering pilot; frozen capture with fresh actor port."""
import os
import sys
import postupdate27_capture_runner_v1 as frozen

BASE_URL='http://127.0.0.1:8028/v1'


def bind(argv):
    def option(name):
        if argv.count(name)!=1 or argv.index(name)+1>=len(argv):raise ValueError('Exact quality option required: '+name)
        return argv[argv.index(name)+1]
    task=option('--instance');seeds={'rich_3471':'2026100200','fastapi_14616':'2026100201'}
    if task not in seeds:raise ValueError('Only frozen validation tasks#1/#78 admitted')
    expected={'--model':frozen.controls.MODEL,'--base-url':BASE_URL,'--context':'32768',
        '--history-mode':'summary','--max-steps':'24','--max-output-tokens':'2048',
        '--tool-timeout-seconds':'60','--temperature':'1','--top-p':'1','--seed':seeds[task]}
    if any(option(k)!=v for k,v in expected.items()):raise ValueError('Prespecified engineering pilot differs')
    version=option('--policy-version') if '--policy-version' in argv else 'base'
    alias=option('--served-model-alias') if '--served-model-alias' in argv else frozen.controls.MODEL
    if (version,alias) not in (('base',frozen.controls.MODEL),('engineering26-p1',frozen.controls.ALIAS)):
        raise ValueError('Exact base or engineering26-p1 policy required')
    if '--summary-model-alias' in argv and option('--summary-model-alias')!=frozen.controls.MODEL:
        raise ValueError('Frozen base compactor required')
    if os.environ.get('GRPO_LAB_K6_EXPECTED_BASE_URL')!=BASE_URL:raise ValueError('Warmactor8028 binding required')
    frozen.capture2.EXPECTED_SERVICE_URL=BASE_URL


def main():
    bind(sys.argv);frozen.main()


if __name__=='__main__':main()
