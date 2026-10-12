"""Default-off same frozen v1 logic with reviewed append-only v2 routes."""
import ast,hashlib,json
from pathlib import Path
_physical=Path(__file__).resolve()
_prior=_physical.with_name('baseline32k-vllm-head-gap-runtime-v1.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='7b49952b725846a98acd085865d12c402ff13424e0621135f642e457c1110082':raise ValueError('Frozen v1 control')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())
PROFILE=HERE/'baseline32k-vllm-head-gap-observer-v2.py'
PROFILE_SHA='20b11d1088735043d552e7bbcad7652b0838aa33967c4ba24c477e58dc9bee11'
def main():print('DEFAULT_OFF_NATIVE_M2_HEAD_GAP_V2_RUNTIME')

if __name__=='__main__':main()
