"""Check native mp repeatability after an executor sampled-output mismatch."""
import argparse
import json
from pathlib import Path

from inference_adk_qat_attention_probe import run,sha
from inference_adk_qat_executor_witness import phase
from inference_adk_qat_prefill_model_witness import compare


def compare_repeat(original,repeated):
    fields=('executor_backend','GPU_UUID','requests_sha256','checkpoint_sha256','config_sha256',
            'native_runner','graph_mode','async_scheduling','policy')
    if original['executor_backend']!='mp' or any(original[k]!=repeated[k] for k in fields):
        raise ValueError('Repeat requires the same actual native mp/model/input/device contract')
    result=compare(original['responses'],repeated['responses'])
    return dict(native_repeat_exact=result['passed'],matched_cases=result['matched_cases'],
        emitted_ID_and_stop_equality=result['emitted_ID_and_stop_equality'])


def worker(capture,reference,output):
    settings=json.loads((reference/'witness.json').read_text());baseline=reference/'baseline.json'
    if sha(baseline)!=settings['baseline_sha256']:raise ValueError('Native baseline response bytes changed')
    original=json.loads(baseline.read_text())
    phase(capture,reference,output,'mp')
    repeated=json.loads((output/'phase.json').read_text());result=compare_repeat(original,repeated)
    result.update(passed=True,GPU_UUID=repeated['GPU_UUID'],original=original,repeated=repeated,
        promoted=False,quality_qualified=False,
        scope='Completed native mp/mp repeat diagnostic only; passed means valid collection, not token equality or quality. Original response bytes are CPU comparison data and never enter the acting model prompt.')
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path);parser.add_argument('--capture',type=Path)
    parser.add_argument('--reference',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.worker:worker(args.capture,args.reference,args.output)
    else:run(json.loads(args.spec.read_text()),args.output,projection=True,worker_script=Path(__file__).name)
