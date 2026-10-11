"""Default-off current-source Adam1 profile; inherited fresh root/lease gates."""
import sys
if __name__ == '__main__' and '--run' not in sys.argv:
    print('{"default_off":true,"GPU_calls":0}'); raise SystemExit
import hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD='sft31-current-first-local-attention-reference-resume-20261011-'
PREFIX='sft31-astra-current-profile-resume-20261011-'
p=HERE/(OLD+'worker-v1.py')
scope={'__name__':'profile_frozen_endpoint','__file__':str(p)}
exec(compile(p.read_bytes(),str(p),'exec'),scope)
source=scope['_compiled']
source=source.replace(OLD,PREFIX)
# Keep native warm/reset/Adam1 endpoint, admission and final export seam.
exec(compile(source,__file__+':current_endpoint','exec'),globals())
COST={**COST,'arm_seconds_max':120,'observer_clone_bytes_per_arm':0,
      'artifact_bytes_per_arm':320*2**20,'source_metadata_bytes':64*2**20}
_original_capture_tensor_source=capture_tensor_source

def capture_tensor_source(source):
    observer=load(HERE/(PREFIX+'observer-v1.py'),'passive_current_profile')
    return observer.phase_source(_original_capture_tensor_source(source))

if __name__=='__main__':main()
