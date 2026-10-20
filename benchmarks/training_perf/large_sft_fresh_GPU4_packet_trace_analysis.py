"""Apply the unchanged launch-correlation analysis to CUDA ordinal4."""
import argparse,inspect,json,resource,signal,time
from pathlib import Path
try:
    from . import large_sft_fresh_GPU0_packet_trace_analysis as parent
except ImportError:
    import large_sft_fresh_GPU0_packet_trace_analysis as parent
SEAMS=(("row['args']['device']==0","row['args']['device']==4"),
    ("schema='large_sft_GPU0_packet_trace_analysis_v1',physical_gpu=0",
     "schema='large_sft_GPU4_packet_trace_analysis_v1',physical_gpu=4"))


def source():
    original=inspect.getsource(parent.analyze);changed=original
    for before,after in SEAMS:assert changed.count(before)==1;changed=changed.replace(before,after,1)
    restored=changed
    for before,after in reversed(SEAMS):restored=restored.replace(after,before,1)
    assert restored==original,'Preserve packet, owner-thread, delayed-kernel correlation and tail checks'
    return changed


namespace=dict(vars(parent));exec(compile(source(),__file__+':unchanged_analysis_GPU4','exec'),namespace)
analyze=namespace['analyze']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--readout',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    resource.setrlimit(resource.RLIMIT_AS,(12*2**30,12*2**30));resource.setrlimit(resource.RLIMIT_CPU,(120,125))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bounded CPU GPU4 packet analysis')));signal.alarm(170)
    began=time.monotonic();proof=json.loads(args.readout.read_text())
    assert proof['passed'] and proof['instrumented_kernel_trace_closed'] and proof['profile_excluded_from_performance_promotion']
    assert proof['all18_owned_gradient_words_exact'] and proof['all880_endpoint_words_exact']
    record=proof['GPU4_packet_kernel_profile']['trace'];path=Path(record['path'])
    assert 0<path.stat().st_size<=512*2**20 and parent.sha(path)==record['sha256']
    with path.open() as file:report=analyze(json.load(file))
    report.update(model_readout=dict(path=str(args.readout),sha256=parent.sha(args.readout)),trace=record,
        source=dict(path=str(Path(__file__).absolute()),sha256=parent.sha(__file__)),analysis_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        CPU_seconds=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
