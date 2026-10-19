"""Fold NVTX call IDs for cost grouping; retain exact physical launch joins."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from types import FunctionType

import small_sft_operator_shapes_summary as parent


def operator_name(name):
    operator,kernel = parent.operator_name(name)
    operator = re.sub(r',\s*op_id\s*=\s*\d+','',operator)
    operator = re.sub(r',\s*input_op_ids\s*=\s*\[.*\]$','',operator)
    return operator,kernel


def summarize(stats,reference):
    # The function gets private globals; the source-pinned reader stays intact.
    grouped = FunctionType(parent.summarize.__code__,dict(vars(parent),operator_name=operator_name))
    actual = grouped(stats,require_shapes=True)
    assert actual['evidence_sha256']==reference['evidence_sha256']
    assert len(actual['rows'])==len(reference['rows'])==6
    for row,old in zip(actual['rows'],reference['rows']):
        for key in ('device','window_ns','local_GPU','MLP','legacy_MLP','recovered_nested_MLP',
                    'phase_activity','shape_annotated_kernel_count'):
            value = list(row[key]) if key=='window_ns' else row[key]
            assert value==old[key],(row['device'],key)
        for key in ('count','summed_ms'):
            assert abs(sum(g[key] for g in row['operator_kernels'])-sum(g[key] for g in old['operator_kernels']))<1e-6
    actual['scope'] += ' Graph bookkeeping seq/op_id/input_op_ids removed only from grouping labels; tensor sizes and kernel names retained. Parent physical joins, windows, phase counts/sums/unions and shape coverage reproduce exactly. These are kernel activity costs, not recoverable critical-path savings or per-GEMM FLOP rates.'
    return actual


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stats',type=Path,required=True)
    parser.add_argument('--summary',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    receipt = root/'benchmarks/results/training_perf/gpu_queue/jobs/small-sft70-operator-shapes-readout-CPU-20261018-v1/receipt.json'
    assert json.loads(receipt.read_text())['exit_code']==0
    closed = json.loads((args.stats/'result.json').read_text())
    assert closed['passed'] and hashlib.sha256(args.summary.read_bytes()).hexdigest()==closed['operator_summary_sha256']
    reference = json.loads(args.summary.read_text())
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest for p,digest in reference['evidence_sha256'].items())
    result = summarize(args.stats,reference)
    result['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with args.output.open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,rows=[dict(device=r['device'],top=r['operator_kernels'][:8]) for r in result['rows']])))
