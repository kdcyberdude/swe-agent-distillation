"""Fresh-port, base-only binding of the frozen exact32k raw capture runner."""
import os
import sys
import postupdate27_capture_runner_v1 as frozen

BASE_URL = 'http://127.0.0.1:8028/v1'


def bind(argv):
    def option(name):
        if argv.count(name) != 1 or argv.index(name)+1 >= len(argv):
            raise ValueError('exact episode option required: '+name)
        return argv[argv.index(name)+1]
    expected={'--model':frozen.controls.MODEL,'--instance':'fastapi_14349',
        '--base-url':BASE_URL,'--context':'32768','--history-mode':'summary',
        '--max-steps':'64','--max-output-tokens':'2048','--compaction-threshold':'24576',
        '--summary-max-tokens':'2048','--seed':'2026100302'}
    if any(option(key)!=value for key,value in expected.items()):
        raise ValueError('prespecified baseline validation episode differs')
    for name in ('--served-model-alias','--summary-model-alias'):
        if name in argv and option(name)!=frozen.controls.MODEL:
            raise ValueError('base-only agent and frozen compactor required')
    if '--policy-version' in argv and option('--policy-version')!='base':
        raise ValueError('base-only policy required')
    if os.environ.get('GRPO_LAB_K6_EXPECTED_BASE_URL') != BASE_URL:
        raise ValueError('fresh root-owned actor endpoint required')
    # The inherited wrapper otherwise keeps the unrelated original port8023.
    frozen.capture2.EXPECTED_SERVICE_URL = BASE_URL


def main():
    bind(sys.argv)
    frozen.main()


if __name__=='__main__':main()
