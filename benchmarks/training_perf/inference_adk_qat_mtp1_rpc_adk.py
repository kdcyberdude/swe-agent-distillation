"""Compose witnessed MTP1/descriptor admission with the qualified host RPC client."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

import inference_adk_qat_mtp1_adk as native
import inference_adk_qat_native_rpc as rpc


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate(spec):
    proof = spec['native_rpc_integration']
    report = Path(proof['report'])
    if (sha(report) != proof['report_sha256']
            or sha(rpc.__file__) != proof['wrapper_sha256']
            or sha(native.__file__) != proof['native_entry_sha256']):
        raise ValueError('RPC integration evidence or native entry source changed')
    closed = json.loads(report.read_text())
    tests = closed['CPU_report']
    if not (closed['passed'] is True and closed['corrected_retention']['exit_code'] == 0
            and tests['passed'] is True and tests['tests'] == 5
            and tests['errors'] == tests['failures'] == 0
            and tests['GPU_initialized'] is False):
        raise ValueError('Require the accepted fresh-namespace RPC integration proof')
    native.validate_joint(spec)


def run(args):
    spec = json.loads(args.spec.read_text())
    validate(spec)
    with rpc.transport(spec) as binding:
        selected = runpy.run_module
        binding.update(native_entry_source_sha256=sha(native.__file__),
            RPC_wrapper_source_sha256=sha(rpc.__file__), native_depth=1,
            original_descriptor_and_model_entry_reused=True,
            quality_transfer_not_evaluated=True)
        with (args.output.parent/'native_rpc_binding.json').open('x') as stream:
            stream.write(json.dumps(binding, indent=2)+'\n')

        def dispatch(mod_name, init_globals=None, run_name=None, alter_sys=False):
            if mod_name == 'inference_adk_qat_fork_run':
                if init_globals is not None or run_name != '__main__' or alter_sys:
                    raise ValueError('Unexpected native fork dispatch contract')
                source = Path(selected.__code__.co_filename)
                if source.resolve() != Path(rpc.__file__).resolve():
                    raise ValueError('Fresh fork dispatch bypasses the qualified RPC wrapper')
                actual = dict(module=mod_name, run_name=run_name, binary=binding['binary'],
                    binary_sha256=binding['binary_sha256'], selected_wrapper_sha256=sha(source),
                    actual_qualified_runpy_dispatch=True,
                    scope='Observed actual fresh fork-run entry through the qualified RPC wrapper. '
                          'Original whole-module AST inverse changes only the client command prefix. '
                          'No model arithmetic, actor/tool, deadline, cancellation or quality change.')
                with (args.output.parent/'native_rpc_dispatch.json').open('x') as stream:
                    stream.write(json.dumps(actual, indent=2)+'\n')
            return selected(mod_name, init_globals=init_globals, run_name=run_name, alter_sys=alter_sys)

        runpy.run_module = dispatch
        try:
            return native.entry()
        finally:
            runpy.run_module = selected


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
