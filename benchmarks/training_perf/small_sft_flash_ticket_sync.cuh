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
            // This fixed kernel has one resident CTA per SM. Its other warps
            // wait at the join, so sleeping the leader cannot expose more work.
        }
        if (observed == key) stopped = failure.load(cuda::memory_order_acquire) != 0;
    }
    // The leader's acquire happens before every writer's next atomicAdd.
    __syncthreads();
    return stopped == 0;
}

__device__ inline void after(const Params& params, int head, int query, int key) {
    // The block join makes every writer's updates happen before the leader's
    // cumulative device release. Separate per-writer device fences are redundant.
    __syncthreads();
    if (threadIdx.x == 0) {
        Atomic(params.tickets[head*((params.seqlen_q+63)/64)+query])
            .store(key+1, cuda::memory_order_release);
    }
    // The fixed native no-double-buffer path joins all threads before another
    // query tile; the persistent entry also joins them before another key job.
}
}  // namespace small_sft_ticket_sync
