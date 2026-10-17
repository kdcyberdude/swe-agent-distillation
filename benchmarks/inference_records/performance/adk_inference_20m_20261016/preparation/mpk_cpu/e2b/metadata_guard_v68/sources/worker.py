"""CPU-only actual pinned-image build, mutation regressions and host microbenchmark."""
import json
from pathlib import Path
import statistics
import time
import torch
from torch.utils.cpp_extension import load

ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
OUT=ART/'e2b_metadata_guard_CPU_v68'
SOURCE=ART/'e2b_metadata_guard_candidate_v68'


def snapshot(tensor):
    storage=tensor.untyped_storage()
    return (tensor.data_ptr(),storage.data_ptr(),storage.nbytes(),tensor.storage_offset(),
        tensor.element_size(),tuple(tensor.shape),tuple(tensor.stride()),tensor.dtype,tensor.device)


def main():
    assert not torch.cuda.is_initialized()
    build=OUT/'build';build.mkdir()
    module=load(name='e2b_metadata_guard_v68',sources=[str(SOURCE/'guard.cpp')],
        extra_cflags=['-O3'],build_directory=str(build),verbose=True,with_cuda=False)
    tests=[]
    def fixture():return {'weight':torch.empty((8,16),dtype=torch.bfloat16),'cache':torch.empty((128,16),dtype=torch.bfloat16)},torch.zeros(1,dtype=torch.int64)
    def reject(name,mutate):
        tensors,position=fixture();guard=module.MetadataGuard(tensors,position)
        mutate(tensors,position)
        try:guard.check(tensors,position)
        except (RuntimeError,TypeError):tests.append(name);return
        raise AssertionError('Missed mutation: '+name)
    reject('shape',lambda t,p:t['weight'].resize_(16,8))
    reject('stride',lambda t,p:t['weight'].transpose_(0,1))
    reject('storage',lambda t,p:t['weight'].set_(torch.empty((8,16),dtype=torch.bfloat16)))
    reject('mapping_replacement',lambda t,p:t.update(weight=t['weight'].clone()))
    reject('dtype',lambda t,p:t.update(weight=t['weight'].float()))
    reject('name',lambda t,p:t.update(other=t.pop('weight')))
    reject('removed',lambda t,p:t.pop('weight'))
    reject('added',lambda t,p:t.update(other=t['weight']))
    reject('position_storage',lambda t,p:p.set_(torch.zeros(1,dtype=torch.int64)))
    reject('position_shape',lambda t,p:p.resize_(1,1))
    tensors,position=fixture();guard=module.MetadataGuard(tensors,position)
    tensors['weight']=tensors['weight'].view_as(tensors['weight'])
    tensors['cache'].fill_(3);position.fill_(112);guard.check(tensors,position)
    tests.append('identical_metadata_alias_and_value_update_allowed')
    tensors={str(i):torch.empty((8,16),dtype=torch.bfloat16) for i in range(512)}
    expected={name:snapshot(value) for name,value in tensors.items()};expected_position=snapshot(position)
    guard=module.MetadataGuard(tensors,position)
    seconds={}
    for name in ('Python','CPP'):
        times=[]
        for _ in range(32):
            started=time.perf_counter()
            if name=='CPP':guard.check(tensors,position)
            else:
                assert {key:snapshot(value) for key,value in tensors.items()}==expected
                assert snapshot(position)==expected_position
            times.append(time.perf_counter()-started)
        seconds[name]=dict(seconds=times,median_seconds=statistics.median(times))
    assert not torch.cuda.is_initialized()
    (OUT/'completion.json').write_text(json.dumps(dict(passed=True,CPU_cases=len(tests),tests=tests,
        CPU_metadata_tensors=512,microbenchmark=seconds,
        scope='512 small CPU tensors, same metadata fields; no GPU-model performance evidence',
        CUDA_initialized=False,GPU_jobs=0,full_quality=False,speed_qualified=False),indent=2)+'\n')
    print(json.dumps(dict(passed=True,CPU_cases=len(tests),median_ms={name:row['median_seconds']*1000 for name,row in seconds.items()},GPU_jobs=0)))


if __name__=='__main__':main()
