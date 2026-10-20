"""Sample diagnostic gradient SHA256; retain every native training check and operation."""
import json
from types import FunctionType

import small_sft62_gradient_batch as original
from small_sft62_sustained_worker import replace_exact

block=replace_exact(original.BLOCK,[
    ('        gradients = hashlib.sha256()\n','        gradients = None\n'),
    ('            gradients.update(g.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())\n',
     '            # Diagnostic hash omitted; all native training checks remain.\n')])
source=('def unhashed(torch,parameters,parameter_names,trajectory,repetition,device):\n'
    '    args = SimpleNamespace(trajectory=trajectory)\n'
    +''.join(line[4:]+'\n' for line in block.splitlines())
    +'    return gradients,norm_squared,saved_gradients,nonzero_a_gradients\n')
scope=dict(original.native.__globals__)
exec(compile(source,__file__+':unhashed-native','exec'),scope)
unhashed=scope['unhashed']


def sampled(repetition):return repetition in (0,1,2) or repetition%64==0


class Validation:
    def __init__(self):
        self.calls=self.audited_gradients=self.unhashed_calls=0
        self.logged_repetitions=[];self.passed=False

    def __call__(self,torch,parameters,names,trajectory,repetition,device):
        if self.calls==0:
            before=original.native(torch,parameters,names,trajectory,1,device)
            after=unhashed(torch,parameters,names,trajectory,1,device)
            if (not torch.equal(before[1],after[1]) or before[3]!=after[3]
                    or before[2].keys()!=after[2].keys()
                    or any(not torch.equal(before[2][k],after[2][k]) for k in before[2])):
                raise ValueError('Exact original native norm/count/snapshots required')
            self.passed=True;self.audited_gradients=len(parameters)
            result=before if repetition==1 else (before[0],before[1],{},before[3])
            self.logged_repetitions.append(repetition)
        elif sampled(repetition):
            result=original.native(torch,parameters,names,trajectory,repetition,device)
            self.logged_repetitions.append(repetition)
        else:
            result=unhashed(torch,parameters,names,trajectory,repetition,device)
            self.unhashed_calls+=1
        self.calls+=1
        return result

    def write(self,output,rank):
        (output/f'rank{rank}.gradient-sampling.json').write_text(json.dumps(dict(
            passed=self.passed,calls=self.calls,audited_gradients=self.audited_gradients,
            logged_repetitions=self.logged_repetitions,unhashed_calls=self.unhashed_calls,
            scope='Only diagnostic SHA256 raw-gradient CPU copy/hash omitted on unsampled updates. Log original hash at warmup/steps1,2/every64; unsampled gradient_sha256 is null, never a fabricated or reused digest. Every native missing/finite/active-A/FP64 per-tensor reduction and sequential add/norm/frozen-base/clip/Adam check unchanged. Warmup same-input native/unhashed norm/count/all snapshots exact. Final400finite replica hashes and all full counters remain mandatory.'),indent=2)+'\n')


def transform(source):
    return replace_exact(original.transform(source),[
        ('"gradient_sha256": gradients.hexdigest()',
         '"gradient_sha256": gradients.hexdigest() if gradients is not None else None')])


runner_source=original.runner_source
install_runner=FunctionType(original.install_runner.__code__,
    {**original.install_runner.__globals__,'Validation':Validation,'transform':transform})
