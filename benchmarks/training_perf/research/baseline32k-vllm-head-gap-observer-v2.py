"""Single warmup eligibility guard before any batch field access; stdlib only."""
import hashlib
from pathlib import Path
from types import ModuleType
SOURCE=Path(__file__).with_name('baseline32k-vllm-head-gap-observer-v1.py')
raw=SOURCE.read_bytes()
if hashlib.sha256(raw).hexdigest()!='95aa58a01cfc33cacb3d0bbe6c68e98d5223c62eb066a6280292eabb014fdb22':raise ValueError('Frozen failed v1 observer')
control=ModuleType('_frozen_head_gap_v1');control.__file__=str(SOURCE);exec(compile(raw,str(SOURCE),'exec'),control.__dict__)

class HeadGapProfile(control.HeadGapProfile):
    def begin(self,runner,scheduler,batch,descriptor,dummy_run):
        # Original dummy/closed/error checks precede any batch access. A null
        # non-dummy input still earns the original diagnostic error, never data.
        if self.closed or self.error or dummy_run or batch is None:
            return control.prior.DecodeProfile.begin(self,runner,scheduler,batch,descriptor,dummy_run)
        return super().begin(runner,scheduler,batch,descriptor,dummy_run)

if __name__=='__main__':print('DEFAULT_OFF_ORIGINAL_DUMMY_ELIGIBILITY_REPAIR')
