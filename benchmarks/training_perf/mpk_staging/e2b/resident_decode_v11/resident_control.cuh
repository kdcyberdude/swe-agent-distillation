// SPDX-License-Identifier: Apache-2.0
#pragma once
#if defined(MPK_E2B_RESIDENT_GREEDY)
#if !defined(MODE_ONEPASS) || defined(MPK_ENABLE_PROFILING) || defined(USE_NVSHMEM)
#error "resident E2B requires singleGPU ONEPASS, no overflowing legacy per-task profiler"
#endif
// State[8] = generated_count,prompt_length,total_cap,stop_code,last_token,
// completed_model_steps,reserved,reserved. stop0running/1EOS/2cap.
__device__ __forceinline__ bool gemma4_is_eos(long long token) {
  return token==1 || token==106 || token==50;
}
__device__ __forceinline__ unsigned long long gemma4_timer64() {
  unsigned long long result;asm volatile("mov.u64 %0, %globaltimer;":"=l"(result));return result;
}
__device__ __forceinline__ bool gemma4_resident_end(RuntimeConfig const &config,size_t iteration) {
  long long *s=config.e2b_resident_state;
  if(!s){asm volatile("trap;");return false;}
  long long count=s[0],prompt=s[1],cap=s[2];
  if(blockDim.x!=128 || !config.e2b_next_token || !config.e2b_current_token ||
     !config.e2b_position || !config.e2b_generated_tokens || !config.e2b_iteration_trace ||
     prompt<1 || prompt>32767 || cap<1 || cap>512 || prompt+cap>32768 || count<1 || count>cap ||
     iteration>511 || s[3]!=0 || *config.e2b_position!=prompt+count-1) {
    asm volatile("trap;");return false;
  }
  long long token;
  if(iteration==0) {
    token=*config.e2b_current_token;
    if(count!=1 || token<0 || token>=262144 || config.e2b_generated_tokens[0]!=token || s[4]!=token || s[5]!=0){asm volatile("trap;");return false;}
  } else {
    if(iteration!=size_t(count)){asm volatile("trap;");return false;}
    token=*config.e2b_next_token; // all-leaves END acquire transitively orders final task's store
    if(token<0 || token>=262144){asm volatile("trap;");return false;}
    config.e2b_generated_tokens[count]=token;
    count++;s[0]=count;s[4]=token;s[5]=iteration;
    *config.e2b_current_token=token;
    *config.e2b_position=prompt+count-1; // next sampled token remains unconsumed on final stop
  }
  if(gemma4_is_eos(token))s[3]=1;
  else if(count==cap)s[3]=2;
  long long *trace=config.e2b_iteration_trace+(count-1)*4;
  trace[0]=static_cast<long long>(gemma4_timer64());trace[1]=static_cast<long long>(iteration);
  trace[2]=*config.e2b_position;trace[3]=token;
  // One scheduler handles the END event; publish all token/state/KV-position
  // changes before existing atom.add.release queue publication of next BEGIN.
  __threadfence();
  return s[3]==0;
}
#endif
