"""Exact torchrun argv parsing only; never configure or launch worker processes."""
import hashlib
import json
from pathlib import Path


def main():
    import torch
    from torch.distributed.run import get_args_parser
    here = Path(__file__).resolve().parent
    old = json.loads((here / 'sft31-packed-gather-decode-native-v1-manifest.json').read_text())
    argv = old['command'][1:]
    worker = next(path for path in argv if path.endswith('/sft31_packed_gather_decode_native_v1.py'))
    try:
        get_args_parser().parse_args(argv)
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError('Retained original ambiguous command unexpectedly parsed')
    new_argv = argv[:]
    new_argv.insert(new_argv.index(worker), '--')
    parsed = get_args_parser().parse_args(new_argv)
    expected = argv[argv.index(worker) + 1:]
    assert parsed.training_script == worker and parsed.training_script_args == expected
    assert parsed.training_script_args[0] == '--run'
    assert parsed.nproc_per_node == '6' and parsed.standalone
    assert not torch.cuda.is_initialized()
    print(json.dumps({'status': 'PASS parser-only launch correction', 'old_command_exit_code': 2,
                      'new_command': [old['command'][0], *new_argv],
                      'training_script': parsed.training_script, 'training_script_args': parsed.training_script_args,
                      'worker_source_sha256': hashlib.sha256(Path(worker).read_bytes()).hexdigest(),
                      'old_manifest_sha256': hashlib.sha256((here / 'sft31-packed-gather-decode-native-v1-manifest.json').read_bytes()).hexdigest(),
                      'cuda_initialized': False, 'worker_processes_started': 0,
                      'scope': 'get_args_parser.parse_args only; no config_from_args, run, launcher, NCCL or CUDA call.'}))


if __name__ == '__main__':
    main()
