"""Recorded-window profiling through the unchanged witnessed native MTP2 entry."""
import argparse
import json
from pathlib import Path
import runpy

from inference_adk_qat_profile_window import install, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    if spec.get('kernel_profile') is not True:
        raise ValueError('This entry is only for the bounded CUDA diagnostic')
    import inference_adk_qat_run as qat
    proof = install(qat, spec['profile_controller_source_sha256'])
    write(args.output.parent / 'profile_window_binding.json', proof)
    runpy.run_module('inference_adk_qat_mtp2_fd_adk', run_name='__main__')


if __name__ == '__main__':
    main()
