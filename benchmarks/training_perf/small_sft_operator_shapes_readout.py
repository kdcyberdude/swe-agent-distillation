"""Original model integrity and vendor reports for the operator-shape diagnostic."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

R = Path(__file__).resolve().parents[2]
O = R/'benchmarks/results/training_perf/small_sft70_20261016'
Q = R/'benchmarks/results/training_perf/gpu_queue/jobs'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(2**20):digest.update(block)
    return digest.hexdigest()


def read(path):return json.loads(path.read_text())


def integrity_source():
    source = (O/'compressed_MLP_scratch_nsys_integrity_close_v1.py').read_text()
    edits = [
        ('OUT=Path(__file__).resolve().parent',"OUT=Path(__file__).resolve().parents[2]/'benchmarks/results/training_perf/small_sft70_20261016'"),
        ('compressed-MLP-scratch-nsys-v1','operator-shapes-nsys-v1'),
        ('small-sft70-compressed-MLP-scratch-nsys-20261018-v1','small-sft70-operator-shapes-nsys-20261018-v1'),
        ('compressed_MLP_scratch_nsys_integrity_closed_v1.json','operator_shapes_model_integrity_closed_v1.json'),
    ]
    changed = source
    for before,after in edits:
        assert changed.count(before)>=1,before
        changed = changed.replace(before,after)
    inverse = changed
    for before,after in reversed(edits):inverse = inverse.replace(after,before)
    assert inverse==source
    return changed


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    job = Q/'small-sft70-operator-shapes-nsys-20261018-v1'
    receipt = read(job/'receipt.json')
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    args.output.mkdir(parents=True,exist_ok=False)
    profile = O/'operator-shapes-nsys-v1'
    assert read(profile/'nsys_result.json')['exit_code']==0
    assert read(profile/'nsys_result.json')['output_bytes']<=2**30
    launch = read(job/'launch.json')
    manifest = read(job/'job.json')
    assert launch['job_sha256']==sha(job/'job.json') and launch['source_sha256']==manifest['source_sha256']
    files = [p for p in profile.iterdir() if p.is_file()]
    files += [job/n for n in ('job.json','launch.json','receipt.json')]
    digests = {str(p):sha(p) for p in files}
    assert digests==read(O/'operator_shapes_nsys_inputs_v1.json')['files']
    (args.output/'inputs.json').write_text(json.dumps(dict(files=digests,scope='Final files hashed after terminal0; rawtrace/modelstates not copied into source archives.'),indent=2)+'\n')
    exec(compile(integrity_source(),__file__+':original-integrity','exec'),dict(__name__='__main__',__file__=__file__))
    native = (R/'benchmarks/training_perf/sft.py').read_text()
    node = next(n for n in ast.parse(native).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    source = ''.join(native.splitlines(True)[node.lineno-1:node.end_lineno])
    before = '    torch.cuda.set_device(rank)\n'
    after = before+'    _sft_shapes_observer.start(torch,rank)\n'
    assert source.count(before)==1
    expected = dict(original_sha256=hashlib.sha256(source.encode()).hexdigest(),changed_sha256=hashlib.sha256(source.replace(before,after,1).encode()).hexdigest(),entry_after_device_before_NCCL=True)
    for rank in range(6):
        observer = read(profile/f'rank{rank}.operator-shapes.json')
        assert observer['rank']==rank and observer['started'] and observer['closed'] and observer['hooks_restored'] and not observer['CLI_only']
        assert observer['rewrites']==[expected]
    copy = args.output/'trace.sqlite'
    shutil.copyfile(profile/'trace.sqlite',copy)
    command = ['/usr/local/cuda-13/bin/nsys','stats','--report',
        'nvtx_gpu_proj_trace,cuda_kern_exec_trace:nvtx-name,cuda_gpu_trace:nvtx-name,nvtx_kern_sum',
        '--format','csv','--output',str(args.output/'report'),str(copy)]
    result = subprocess.run(command,capture_output=True,text=True,timeout=90)
    (args.output/'stdout').write_text(result.stdout)
    (args.output/'stderr').write_text(result.stderr)
    assert result.returncode==0,result.stderr[-3000:]
    reports = sorted(args.output.glob('report*.csv'))
    assert len(reports)==4 and all(p.stat().st_size for p in reports)
    prerequisite = Q/'small-sft70-operator-shapes-summary-CPU-20261018-v1'
    assert read(prerequisite/'receipt.json')['exit_code']==0
    assert read(O/'operator-shapes-summary-CPU-v1/result.json')['passed']
    from small_sft_operator_shapes_summary import summarize
    summary = summarize(args.output,require_shapes=True)
    summary_path = O/'operator_shapes_nsys_summary_v1.json'
    with summary_path.open('x') as stream:stream.write(json.dumps(summary,indent=2)+'\n')
    assert all(sha(Path(p))==digest for p,digest in digests.items())
    import torch
    assert not torch.cuda.is_initialized()
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,command=command,
        original_model_integrity=str(O/'operator_shapes_model_integrity_closed_v1.json'),observer_ranks=6,
        operator_summary=str(summary_path),operator_summary_sha256=sha(summary_path),
        inputs_unchanged=True,reports={str(p):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in reports},
        scope='Original400finite/equalreplica/cache/PLE/work/source/30-23GiB/8compressedstore gates plus six observer lifecycle/source proofs. Vendor reports on analysiscopy, inclusive scopes overlap. Diagnostic only; no MFU, numerical-reference, quality or cross-device critical-path qualification.'),indent=2)+'\n')
