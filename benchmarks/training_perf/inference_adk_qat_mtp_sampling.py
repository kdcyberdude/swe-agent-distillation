"""Native near32K sampling-state diagnostic preserving the original protocol."""
import argparse
import json
from pathlib import Path
import shutil

from inference_adk_qat_attention_probe import run
from inference_adk_qat_mtp_phase import worker, write


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--spec', type=Path)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        worker(args.capture, args.reference, args.output,
               worker_extension='inference_adk_qat_mtp_sampling_worker.MtpSamplingWorkerExtension')
        result = json.loads((args.output / 'results.json').read_text())
        result.update(native_sampling_capture=True, performance_qualified=False)
        result['scope'] = 'Native sampling-state capture; all timings unqualified. ' + result['scope']
        write(args.output / 'results.json', result)
    else:
        assert shutil.disk_usage('/alex/gemma_swe_artifacts').free >= 20 * 2**30
        run(json.loads(args.spec.read_text()), args.output, projection=True, worker_script=Path(__file__).name)
