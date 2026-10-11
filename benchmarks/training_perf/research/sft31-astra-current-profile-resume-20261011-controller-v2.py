"""Profile V2 controller selects only the bounded V2 worker/AP."""
import sys
if __name__=='__main__' and '--run' not in sys.argv:
    print('{"default_off":true,"GPU_calls":0}');raise SystemExit
import os
os.environ['NUMEXPR_MAX_THREADS']='4'
os.environ['NUMEXPR_NUM_THREADS']='4'
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREFIX='sft31-astra-current-profile-resume-20261011-'
p=HERE/(PREFIX+'controller-v1.py')
ns={'__name__':'profile_v1_controller','__file__':str(p)}
exec(compile(p.read_bytes(),str(p),'exec'),ns)
source=ns['source']
before="HERE/(PREFIX+'worker-v1.py')";after="HERE/(PREFIX+'worker-v2.py')"
assert source.count(before)==2
source=source.replace(before,after)
exec(compile(source,__file__+':bounded_worker_identity','exec'),globals())
