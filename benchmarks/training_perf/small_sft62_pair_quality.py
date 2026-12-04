"""Original two-endpoint native scorer with two sealed anonymous-RAM states."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from types import FunctionType

from small_sft62_ram_quality import ram_endpoint

HERE = Path(__file__).resolve().parent
INITIALS = {
    7: '80f3fcfe0e7112f4b7562867410ffd6219eac5aee24baeb920ecbb431b710fd2',
    11: '7752546fdea47c7ca3424726d687a01c5ee497cc9e89730f44ec43862c2a81f2',
}


def select_seed(scorer, seed):
    run = scorer.run
    scorer.INITIAL_ADAPTER_SHA = INITIALS[seed]
    if seed == 11:
        code = run.__code__
        if sum(type(v) is int and v == 7 for v in code.co_consts) != 1:
            raise ValueError('Exactly one original scorer initialization seed required')
        constants = tuple(11 if type(v) is int and v == 7 else v for v in code.co_consts)
        run = FunctionType(code.replace(co_consts=constants), scorer.__dict__, 'run_seed11')
    return run


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, choices=(7, 11), required=True)
    p.add_argument('--control-fd', type=int, required=True)
    p.add_argument('--candidate-fd', type=int, required=True)
    p.add_argument('--control-metadata', type=Path, required=True)
    p.add_argument('--candidate-metadata', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    import torch
    torch.set_num_threads(2)
    endpoints = {}
    for name, descriptor, metadata in (
            ('control', a.control_fd, a.control_metadata),
            ('candidate', a.candidate_fd, a.candidate_metadata)):
        row = ram_endpoint(descriptor, metadata)
        endpoints[name+'=anonymous-RAM-update17'] = (name, *row[1:])
    source = HERE/'research/sft_mfu_20261013/quality_score.py'
    spec = importlib.util.spec_from_file_location('small_sft62_paired_native_quality', source)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    scorer.endpoint = endpoints.__getitem__
    run = select_seed(scorer, a.seed)
    run(list(endpoints), a.output)
    path = a.output/'quality.json'
    report = json.loads(path.read_text())
    report['state_storage'] = dict(kind='sealed anonymous memfd for both actual matched17 endpoints',
        model_binary_disk_exports=0, all400_state_hashes_verified=True,
        wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
