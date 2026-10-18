"""Prove primitive filtering on the original replay contexts before CUDA routing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    assert os.environ.get('CUDA_VISIBLE_DEVICES','')==''
    import torch
    import small_sft_native_add_observer as observer
    import small_sft_native_add_primitive as candidate
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized() and torch.version.debug is False
    root = Path(__file__).resolve().parents[2]
    output = root/'benchmarks/results/training_perf/small_sft70_20261016'
    evidence = output/'native-add-observer-replay-CPU-v2/result.json'
    assert json.loads(evidence.read_text())['passed']
    include = Path(torch.__file__).parent
    cpp, binary = args.output/'observer.cpp',args.output/'observer.so'
    cpp.write_text(candidate.primitive(observer.SOURCE))
    command = ['c++','-std=c++17','-shared','-fPIC','-O2','-DNDEBUG',
        '-D_GLIBCXX_USE_CXX11_ABI='+str(int(torch.compiled_with_cxx11_abi())),
        '-I'+str(include/'include'),str(cpp),'-o',str(binary),
        '-L'+str(include/'lib'),'-Wl,-rpath,'+str(include/'lib'),'-ltorch_cpu','-lc10']
    build = subprocess.run(command,capture_output=True,text=True,timeout=90)
    (args.output/'build.stdout').write_text(build.stdout)
    (args.output/'build.stderr').write_text(build.stderr)
    assert build.returncode==0,build.stderr[-4000:]
    replay = Path(__file__).with_name('small_sft_native_add_observer_replay_counts.py').read_text()
    edits = [
        ("assert counts[3]==rows[0]['counters'][3]+42 and counts[6]==3, counts",
         "assert counts[3]==rows[0]['counters'][3] and counts[6]==1, counts"),
        ('Seven checkpoints with three replay additions each produce42 extra nested native records over the measured flat control, including all ordinary backward accumulation records, and identical gradients. This mechanism is consistent with, but does not prove attribution of,42 full-model callback errors;',
         'Primitive filtering selects the same measured number of native additions with depth1 in ordinary and cached cases, removing42 Python wrapper records with identical gradients and original cache accounting;'),
    ]
    for before,after in edits:
        assert replay.count(before)==1
        replay = replay.replace(before,after,1)
    worker = args.output/'replay_worker.py'
    worker.write_text(replay)
    environment = dict(os.environ,PYTHONPATH=str(Path(__file__).parent))
    calls = [
        [sys.executable,str(worker),'--library',str(binary),'--output',str(args.output/'replay')],
        [sys.executable,str(Path(__file__).with_name('small_sft_native_add_primitive.py')),
         '--output',str(args.output/'selective')],
    ]
    for index,call in enumerate(calls):
        result = subprocess.run(call,capture_output=True,text=True,timeout=100,env=environment)
        (args.output/f'worker{index}.stdout').write_text(result.stdout)
        (args.output/f'worker{index}.stderr').write_text(result.stderr)
        assert result.returncode==0,result.stderr[-4000:]
    for path in (args.output/'replay/result.json',args.output/'selective/result.json'):
        assert json.loads(path.read_text())['passed']
    assert not torch.cuda.is_initialized()
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,build_command=command,
        prerequisite_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),
        observer_library_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        selective_library_sha256=hashlib.sha256((args.output/'selective/selective.so').read_bytes()).hexdigest(),
        scope='CPU proof of dispatch-mode primitive filtering, exact replay gradients and cache counts, plus CUDA selector build and original CPU exclusion/invalid-configuration/native-reuse checks. Original concurrency/API zero-error gate is unchanged. No CUDA routing or actual model qualification.'),indent=2)+'\n')
