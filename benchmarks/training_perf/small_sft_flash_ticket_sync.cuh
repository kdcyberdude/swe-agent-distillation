// Fixed local512/D256 diagnostic: ordered native dQ commits, bounded waits.
#pragma once
#include <cuda/atomic>

namespace small_sft_ticket_sync {
using Atomic = cuda::atomic_ref<int, cuda::thread_scope_device>;
struct Params : FLASH_NAMESPACE::Flash_bwd_params {
    int* tickets;
    int* control;  // next job, failure (neither is a floating-point accumulator)
};

__device__ inline bool before(const Params& params, int head, int query, int key) {
    __shared__ int stopped;
    if (threadIdx.x == 0) {
        stopped = 0;
        Atomic ticket(params.tickets[head*((params.seqlen_q+63)/64)+query]);
        Atomic failure(params.control[1]);
        const unsigned long long start = clock64();
        int observed;
        while ((observed = ticket.load(cuda::memory_order_acquire)) != key) {
            if (observed > key || failure.load(cuda::memory_order_relaxed) != 0
                    || clock64()-start > 4000000000ULL) {
                failure.store(1, cuda::memory_order_release);
                stopped = 1;
                break;
            }
            __nanosleep(64);
        }
        if (observed == key) stopped = failure.load(cuda::memory_order_acquire) != 0;
    }
    // The leader's acquire happens before every writer's next atomicAdd.
    __syncthreads();
    return stopped == 0;
}

__device__ inline void after(const Params& params, int head, int query, int key) {
    // Every writer orders its FP32 atomic updates before publication. The block
    // barrier joins them before the leader releases the next key's ticket.
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        Atomic(params.tickets[head*((params.seqlen_q+63)/64)+query])
            .store(key+1, cuda::memory_order_release);
    }
    __syncthreads();
}
}  // namespace small_sft_ticket_sync
