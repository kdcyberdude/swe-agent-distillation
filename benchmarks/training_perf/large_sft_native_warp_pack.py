"""Native warp-tree softmax with causal/local mask loads and dualBF16 stores.

An experimental sibling of the large-row fusion. Keep PyTorch's represented
FP32 probability arithmetic; require full probability/pack byte checks.
"""
from functools import lru_cache
import hashlib
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_native_softmax_pack as parent
except ImportError:
    import large_sft_native_softmax_pack as parent

WARP_SHA = '743d0b00559cb24464777558110c86960964696f8371b09f5bff5f70f016bfc6'
WARP_PATH = Path(__file__).parent.parent/'results/training_perf/large_sft_mfu40_20261015/research_sources/PersistentSoftmax.cuh'


def warp_source(source):
    assert hashlib.sha256(source.encode()).hexdigest() == WARP_SHA
    reduction = parent.section(source,'template <typename acc_t, int WARP_BATCH, int WARP_SIZE, template<typename> class ReduceOp>',
        '// The softmax_warp_* methods perform softmax forward and backward propagation')
    start = 'template <typename input_t, typename output_t, typename acc_t, int log2_elements, bool is_log_softmax, bool is_masked, int WARP_SIZE_PARAM>\n__global__ void softmax_warp_forward('
    end = 'template <typename input_t, typename output_t, typename acc_t, int log2_elements, bool is_log_softmax, bool is_masked, int WARP_SIZE_PARAM>\n__global__ void softmax_warp_backward('
    original = parent.section(source,start,end)
    seams = [('softmax_warp_forward(output_t *dst, const input_t *src,',
        'pack_warp_forward(output_t *dst, __nv_bfloat16 *high, __nv_bfloat16 *low, int query_start, int query_length, int key_start, int window, const input_t *src,'),
        ('    dst += idx_offset;', '    if (dst) dst += idx_offset;\n    high += idx_offset; low += idx_offset;'),
        ('elements[i][it] = src[i*element_count+it*WARP_SIZE];',
         'const int query = query_start + (first_batch+i)%query_length;\n'
         '                const int key = key_start + element_index;\n'
         '                elements[i][it] = key <= query && (window == 0 || key > query-window) ? src[i*element_count+it*WARP_SIZE] : -std::numeric_limits<acc_t>::infinity();'),
        ('dst[i*element_count+it*WARP_SIZE] = elements[i][it] - max_value[i] - sum[i];',
         'store_warp_value(dst,high,low,i*element_count+it*WARP_SIZE,elements[i][it] - max_value[i] - sum[i]);'),
        ('dst[i*element_count+it*WARP_SIZE] = std::numeric_limits<acc_t>::quiet_NaN();',
         'store_warp_value(dst,high,low,i*element_count+it*WARP_SIZE,std::numeric_limits<acc_t>::quiet_NaN());'),
        ('dst[i*element_count+it*WARP_SIZE] = elements[i][it] / sum[i];',
         'store_warp_value(dst,high,low,i*element_count+it*WARP_SIZE,elements[i][it] / sum[i]);')]
    changed = original
    for before,after in seams:
        assert changed.count(before) == 1
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(seams):inverse = inverse.replace(after,before,1)
    assert inverse == original
    return reduction+STORE+changed+LAUNCH


STORE = r'''
__device__ __forceinline__ void store_warp_value(float* dst,__nv_bfloat16* high,
                                                __nv_bfloat16* low,int index,float p) {
    const __nv_bfloat16 h = __float2bfloat16_rn(p);
    high[index] = h;
    low[index] = __float2bfloat16_rn(__fsub_rn(p,__bfloat162float(h)));
    if (dst) dst[index] = p;
}
'''

LAUNCH = r'''
std::vector<at::Tensor> warp_pack(at::Tensor input,int query_start,int query_length,
                                int key_start,int window,bool debug) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type()==at::kFloat && input.is_contiguous());
    const int classes=input.size(-1),rows=input.numel()/classes;
    TORCH_CHECK(classes>=1024 && classes<=2048);
    TORCH_CHECK(query_length>0 && query_length<=1024 && rows%query_length==0);
    TORCH_CHECK(query_start>=0 && key_start>=0 && key_start<=query_start);
    TORCH_CHECK(query_start+query_length==key_start+classes && (window==0 || window==1024));
    auto high=at::empty_like(input,input.options().dtype(at::kBFloat16));
    auto low=at::empty_like(high);
    auto p=debug ? at::empty_like(input) : at::empty({0},input.options());
    const dim3 threads(32,4);
    if (classes == 1024) {
        pack_warp_forward<float,float,float,10,false,false,32><<<(rows+3)/4,threads,0,at::cuda::getCurrentCUDAStream()>>>(
            debug ? p.data_ptr<float>() : nullptr,
            reinterpret_cast<__nv_bfloat16*>(high.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(low.data_ptr<at::BFloat16>()),
            query_start,query_length,key_start,window,input.data_ptr<float>(),rows,classes,classes);
    } else {
        pack_warp_forward<float,float,float,11,false,false,32><<<(rows+3)/4,threads,0,at::cuda::getCurrentCUDAStream()>>>(
            debug ? p.data_ptr<float>() : nullptr,
            reinterpret_cast<__nv_bfloat16*>(high.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(low.data_ptr<at::BFloat16>()),
            query_start,query_length,key_start,window,input.data_ptr<float>(),rows,classes,classes);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {high,low,p};
}
'''


def render(source,license_text):
    original = parent.render(source,license_text)
    before = '}\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("pack",&at::native::sft_softmax_pack::pack);}'
    after = warp_source(WARP_PATH.read_text())+'}\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {' \
        'm.def("pack",&at::native::sft_softmax_pack::pack);' \
        'm.def("warp_pack",&at::native::sft_softmax_pack::warp_pack);}'
    assert original.count(before) == 1
    return original.replace(before,after,1)


@lru_cache(maxsize=1)
def bind(*args):
    function = FunctionType(parent.bind.__wrapped__.__code__,{**vars(parent),'render':render},'bind')
    return function(*args)
