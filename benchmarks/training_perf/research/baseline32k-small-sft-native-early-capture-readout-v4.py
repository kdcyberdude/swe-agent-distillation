"""Reuse the frozen compact reader for the closed native capture on NVMe."""
import argparse
from pathlib import Path

prior = __import__('baseline32k-small-sft-native-early-capture-readout-v1')
observer = __import__('baseline32k-SFT600-observer-v1')
JOB = Path('/alex/gemma-swe-training-perf/native-early-capture-v4-queue/jobs/baseline32k-small-SFT-native-early-capture-v4')
OUTPUT = prior.HERE / 'baseline32k-small-sft-native-early-capture-readout-v4.json'
run = observer.private(prior.run, None, [
    ('baseline32k-small-sft-native-early-capture-PREP-v2.json',
     'baseline32k-small-sft-native-early-capture-PREP-v4.json', 2),
    ('baseline32k_small_SFT_native_early_capture_readout_v1',
     'baseline32k_small_SFT_native_early_capture_readout_v4', 1)],
    globals_override=dict(JOB=JOB, OUTPUT=OUTPUT, __file__=str(Path(__file__).resolve())))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--read-closed', action='store_true')
    if parser.parse_args().read_closed:
        run()
    else:
        print('{"default_off":true,"tensor_payload_reads":0,"GPU_calls":0}')
