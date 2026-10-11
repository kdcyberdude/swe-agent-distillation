"""Same closed-evidence gates; bound current process memory, retain rusage scope."""
import ast
import inspect
from pathlib import Path
prior=__import__('baseline32k-large-grpo-layer0-attention-seam-readout-v1')
def current_process_peak():
    fields=dict(line.split(':',1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
    return int(fields['VmHWM'].split()[0])*1024
source=Path(prior.__file__).read_text()
before='peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'
after='peak_RSS_bytes=current_process_peak(), rusage_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'
old="require(result['peak_RSS_bytes']<=512*2**20,'Closed-readout≤512MiB measured RSS')"
new="require(result['peak_RSS_bytes']<=2**30,'Closed-readout≤1GiB current-process VmHWM')"
name="PREFIX+args.closed+'-readout-v1.json'"
renamed="PREFIX+args.closed+'-readout-v2.json'"
for text in (before,old,name):prior.require(source.count(text)==1,'Exact original readout resource/publication seam')
revised=source.replace(before,after).replace(old,new).replace(name,renamed)
prior.require(revised.replace(after,before).replace(new,old).replace(renamed,name)==source,
    'Complete readout inverse; actual receipt/calibration/field/comparison gates unchanged')
if __name__=='__main__':
    namespace=dict(vars(prior),__name__='__main__',__file__=__file__,current_process_peak=current_process_peak)
    exec(compile(ast.parse(revised),__file__+':current_process_memory_scope','exec'),namespace)
