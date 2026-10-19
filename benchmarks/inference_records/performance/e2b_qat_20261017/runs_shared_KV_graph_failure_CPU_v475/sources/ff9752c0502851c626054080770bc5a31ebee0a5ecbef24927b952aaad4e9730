"""Native/split2/native diagnostic sharing the loaded model and prefix KV bytes."""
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
            worker_extension='inference_adk_qat_mtp_shared_graph_worker.MtpSharedGraphWorkerExtension')
        result = json.loads((args.output / 'results.json').read_text())
        profile = json.loads((args.output / 'profile.json').read_text())
        graphs = result['attention_policy']['shared_graphs']
        assert graphs['prepared'] and not graphs['candidate_active'] and graphs['candidate_python_calls'] > 0
        assert profile['native_graphs_restored']
        assert any(r.get('q5_candidate_graph_replayed') for r in profile['frames'])
        result['scope'] = ('Shared-model/shared-KV native/split2/native FULL graph diagnostic; '
            'both variants captured before cold warmup. No broad quality or MFU promotion. ' + result['scope'])
        write(args.output / 'results.json', result)
    else:
        assert shutil.disk_usage('/alex/gemma_swe_artifacts').free >= 20 * 2**30
        run(json.loads(args.spec.read_text()), args.output, projection=True, worker_script=Path(__file__).name)
