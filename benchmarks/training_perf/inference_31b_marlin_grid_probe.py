"""Bounded explicit-grid follow-up to the unchanged NCCL/Marlin calibration."""
import argparse
import json
from pathlib import Path

import inference_31b_nccl_marlin_causal as base
from inference_31b_marlin_grid import GridKernel

MODES=('standalone','pending','communication_complete','reserved_pending')


def install(spec):
    import vllm
    from safetensors.torch import save_file
    assert base.sha(Path('/code/marlin_grid.so'))==spec['shim_sha256']
    assert base.sha(Path(vllm.__file__).parent/'_C_stable_libtorch.abi3.so')==spec['native_library_sha256']
    original_factory=base.prepared_kernel;original_condition=base.run_condition
    state=dict(mode=None,case=0)

    class Adapter:
        def __init__(self,native,layer):
            self.native=native;self.grid=GridKernel(native,layer,Path('/code/marlin_grid.so'));self.checked=set()

        def apply_weights(self,layer,batch):
            import torch
            count=batch.shape[0]
            if count not in self.checked:
                expected=self.native.apply_weights(layer,batch)
                full=self.grid.apply(batch,0)
                expected,full=expected.cpu(),full.cpu()
                same=torch.equal(expected,full)
                save_file(dict(native=expected,full_grid_shim=full),f'/work/results/host_abi_M{count}.safetensors')
                Path(f'/work/results/host_abi_M{count}.json').write_text(json.dumps(dict(
                    full_grid_native_output_identical=bool(same),physical_sms=self.grid.physical_sms))+'\n')
                if not same:raise ValueError('Full-grid host ABI check failed; no reserved-grid admission')
                self.checked.add(count)
            if state['mode']=='reserved_pending' and count==1024:return self.grid.apply(batch,4)
            return self.native.apply_weights(layer,batch)

    def factory(*args):
        native,layer=original_factory(*args)
        return Adapter(native,layer),layer

    def condition(mode,enqueue,wait,measure):
        if mode not in MODES:raise ValueError('Unknown grid condition')
        state['mode']=mode
        try:
            value,timing=original_condition('pending' if mode=='reserved_pending' else mode,enqueue,wait,measure)
            # Capture before the inherited strict comparison can stop the run,
            # outside CUDA-event timing and after communication has drained.
            save_file(dict(output=value.cpu()),f"/work/results/case{state['case']:02d}.safetensors")
            state['case']+=1
            return value,timing
        finally:state['mode']=None

    base.prepared_kernel=factory;base.run_condition=condition;base.MODES=MODES


def role(rank,spec,pipe):
    install(spec);base_role(rank,spec,pipe)
    if rank==0:
        path=Path('/work/results/receiver.json');result=json.loads(path.read_text())
        result.update(native_only=False,device_kernel_unchanged=True,explicit_grid_prefill=166,
            decode_grid_unchanged=True,model_quality_qualified=False,useful_32K_MFU_qualified=False)
        path.write_text(json.dumps(result,indent=2)+'\n')


base_role=base.role


def command(spec):
    cmd=base_command(spec)
    cmd[cmd.index('/code/inference_31b_nccl_marlin_causal.py')]='/code/'+Path(__file__).name
    return cmd


base_command=base.command


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path)
    args=parser.parse_args();spec=json.loads(args.spec.read_text())
    if args.worker:
        base.role=role;base.worker(spec)
    else:
        base.command=command;base.launch(spec,args.output)
