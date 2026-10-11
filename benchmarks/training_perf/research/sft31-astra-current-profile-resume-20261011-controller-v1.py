"""Current native Adam1 controller and corrected explicit productive-update contract."""
import sys
if __name__=='__main__' and '--run' not in sys.argv:
    print('{"default_off":true,"GPU_calls":0}');raise SystemExit
import os
os.environ["NUMEXPR_MAX_THREADS"]="4"
os.environ["NUMEXPR_NUM_THREADS"]="4"
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD='sft31-current-first-local-attention-reference-resume-20261011-'
PREFIX='sft31-astra-current-profile-resume-20261011-'
p=HERE/(OLD+'controller-v1.py')
scope={'__name__':'profile_frozen_controller','__file__':str(p)}
exec(compile(p.read_bytes(),str(p),'exec'),scope)
source=scope['_compiled'].replace(OLD,PREFIX).replace('rank{i}.attention.json','rank{i}.profile.json')
# PREP explicitly contains productive_updates=1, preserving the native N1 verifier.
exec(compile(source,__file__+':current_native_profile_controller','exec'),globals())
