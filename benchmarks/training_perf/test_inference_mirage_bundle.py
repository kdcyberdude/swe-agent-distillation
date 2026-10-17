import pytest

from benchmarks.training_perf.inference_mirage_bundle import instrument


SOURCE='''#include "runtime.h"
__global__ void __launch_bounds__(128) custom_kernel_7(bfloat16_t* __restrict__ y, bfloat16_t const* __restrict__ x, bfloat16_t const* __restrict__ w) {
  y[threadIdx.x]=x[threadIdx.x]*w[threadIdx.x];
}
static void _execute_mugraph(std::vector<void const*> a,std::vector<void*> b,void* buf,cudaStream_t stream,void*) {
  custom_kernel_7<<<grid,block,smem,stream>>>(y,x,w);
}
'''


def test_device_replay_counter_and_snapshot_preserve_generated_math():
    result=instrument(SOURCE,5376)
    assert 'y[threadIdx.x]=x[threadIdx.x]*w[threadIdx.x];' in result
    assert 'atomicAdd(&mirage_hits, 1ULL)' in result
    assert 'i<5376' in result and 'mirage_last_input[i]=x[i]' in result
    assert '>>>(y,x,w, (bfloat16_t*)buf);' in result
    assert 'execute_mugraph({x,weight},{y},last_input,stream,nullptr)' in result


def test_ambiguous_multi_kernel_graph_is_rejected():
    with pytest.raises(ValueError,match='exactly one'):
        instrument(SOURCE+SOURCE,5376)
