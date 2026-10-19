"""Extract exact native GDN device arithmetic into a 128-thread callback.

Source preparation only. Virtual token-warps and16-row chunks retain native
four recurrent value rows per warp; no native floating expression is changed.
"""
import argparse
import hashlib
import json
from pathlib import Path

EXPECTED='9581d256847b1922b21a54c39086d92da4f402b7310b0e8649e45ec0cae341fe'


def lower(source,output):
    raw=source.read_text()
    if hashlib.sha256(source.read_bytes()).hexdigest()!=EXPECTED:raise ValueError('Exact pinned native GDN source changed')
    begin=raw.index('namespace {')+len('namespace {')
    end=raw.index('\ntemplate <typename StateT, int ValueHeadsPerKeyHead, bool SigmoidGate>\nvoid launch_gdn_decode_post_conv_mtp(')
    body=raw[begin:end];edits=[]
    def change(old,new,count=1):
        nonlocal body
        if body.count(old)!=count:raise ValueError('Ambiguous native GDN transform: '+old)
        body=body.replace(old,new);edits.append(dict(before=old,after=new,count=count))
    change('constexpr int kThreads = 256;','constexpr int kThreads = 128;')
    change('constexpr int kChunkV = 32;','constexpr int kChunkV = 16;')
    change('__global__ __launch_bounds__(kThreads, 2) void gdn_decode_post_conv_mtp_kernel(',
           '__device__ __forceinline__ void original_gdn_post_conv_callback(')
    change('GdnDecodeStrides strides) {','GdnDecodeStrides strides, int request, int value_head) {')
    change('  const int request = blockIdx.x;\n  const int value_head = blockIdx.y;\n','')
    change('  if (warp < num_tokens) {\n    const int t = warp;',
           '  for (int t = warp; t < num_tokens; t += kWarps) {',2)
    prefix='''// SPDX-License-Identifier: Apache-2.0
// Derived from pinned vLLM ced6857afa0ea7b2e3f0846a62e1394e90f15607.
// CPU-prepared callback only; GPU/native/state/quality gates remain unrun.
#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace qwen_original_gdn_v3 {
'''
    suffix='''
static_assert(kThreads==128 && kWarps==4 && kRowsPerWarp==4,
              "Keep exact native four-row warp arithmetic");
static_assert(kChunkV*kNumChunks==128,"Preserve all value rows");
}  // namespace qwen_original_gdn_v3
'''
    text=prefix+body+suffix;output.write_text(text)
    return dict(CPU_only=True,GPU_executed=False,device_compiled=False,
        source=str(source),source_sha256=EXPECTED,output=str(output),output_sha256=hashlib.sha256(text.encode()).hexdigest(),
        replacements=edits,
        state_dtype_requirement='float/FP32 instantiation only for this original Qwen milestone; do not instantiate BF16 state',
        callback_scope='One actual value-head/request per128threadCTA. Original floating expressions,128-elementwarpXOR reductions,FP32 state stores,BF16 core-output rounding and gated-norm expressions retained. Token-warp assignment/chunk-size/memory-copy scheduling changed and require actual native/device audits.',
        static_shared_bytes_float32=2*16*128*4+2*8*128*4+2*8*128*2+2*8*4,
        remaining=['Compile actual128threadcallback onSM89/SM120','Bind actual post-convolution inputs/state/metadata before replay',
            'Restore accepted-state columns andtrainedMTP4 ownership inrealruntime','TaskABI/actualshared-memorybudget/occupancy/trace','unchanged numerical/fullquality gates'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    a=p.parse_args();a.manifest.write_text(json.dumps(lower(a.source,a.output),indent=2)+'\n')
