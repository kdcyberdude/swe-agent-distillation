"""Source-only scratch lowering; sealed native arithmetic remains byte-identical."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).parent
BASE=HERE.parent/'device_v3/original_gdn_callback.cuh'
BASE_SHA='a8422e87d24f679bc99ffed498984678b20a63c8a0b74677cb590ebe75e7e357'
OLD='''  __shared__ StateT shared_state[2][kChunkV][kDimK];
  __shared__ float shared_q[kMaxMtpTokens][kDimK];
  __shared__ float shared_k[kMaxMtpTokens][kDimK];
  __shared__ __nv_bfloat16 shared_v[kMaxMtpTokens][kDimV];
  __shared__ __nv_bfloat16 shared_out[kMaxMtpTokens][kDimV];
  __shared__ float shared_decay[kMaxMtpTokens];
  __shared__ float shared_beta[kMaxMtpTokens];'''
NEW='''  // Per-CTA MPK extern-shared scratch: caller provides 16-byte alignment.
  // Capacity is the actual generated worker compile-time dynamic budget.
  static_assert(std::is_same<StateT,float>::value, "Original FP32 recurrent state only");
  static_assert(ScratchBytes>=28736, "GDN scratch exceeds worker capacity");
  auto shared_state=reinterpret_cast<StateT (*)[kChunkV][kDimK]>(scratch+0);
  auto shared_q=reinterpret_cast<float (*)[kDimK]>(scratch+16384);
  auto shared_k=reinterpret_cast<float (*)[kDimK]>(scratch+20480);
  auto shared_v=reinterpret_cast<__nv_bfloat16 (*)[kDimV]>(scratch+24576);
  auto shared_out=reinterpret_cast<__nv_bfloat16 (*)[kDimV]>(scratch+26624);
  auto shared_decay=reinterpret_cast<float*>(scratch+28672);
  auto shared_beta=reinterpret_cast<float*>(scratch+28704);'''
REPLACEMENTS=[('#include <cstdint>','#include <cstdint>\n#include <type_traits>'),('qwen_original_gdn_v3','qwen_original_gdn_v6'),('template <typename StateT, int ValueHeadsPerKeyHead, bool SigmoidGate>','template <typename StateT, int ValueHeadsPerKeyHead, bool SigmoidGate, int ScratchBytes>'),('GdnDecodeStrides strides, int request, int value_head) {','GdnDecodeStrides strides, int request, int value_head, unsigned char* scratch) {'),(OLD,NEW)]
def generate():
    raw=BASE.read_bytes();assert hashlib.sha256(raw).hexdigest()==BASE_SHA
    s=raw.decode()
    for before,after in REPLACEMENTS:
        assert s.count(before)>=1;s=s.replace(before,after)
    (HERE/'original_gdn_scratch.cuh').write_text(s)
if __name__=='__main__':generate()
