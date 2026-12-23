// FlashAttention NHD pages, four KV heads, head size 128, 16-bit elements.
// A block moves exactly one token. Each warp moves one K/V head. Values
// are 16-byte words; there is no floating-point conversion.
#include <cuda_runtime.h>
#include <stdint.h>

template<bool restore>
__global__ void move_tokens(uint4* pages, uint4* kv, const int64_t* slots,
                            int n, int64_t capacity) {
    const int token = blockIdx.x;
    const int i = threadIdx.x;
    const int64_t slot = slots[token];
    if (slot < 0 || slot >= capacity) {
        // The entry point validates the CPU map before the transfer.
        // Do not silently wrap a corrupt device address.
        asm volatile("trap;");
        return;
    }
    const int64_t page_word = slot * 128 + i;
    const int64_t record_word = ((i >> 4) & 1) * (int64_t(n) * 64)
                                  + token * 64 + (i >> 5) * 16 + (i & 15);
    if (restore) pages[page_word] = kv[record_word];
    else kv[record_word] = pages[page_word];
}

// Launch on the caller's stream. It is the owner of all three buffers
// through the original completion event. The caller sets the CUDA device.
extern "C" int dkv_move(void* pages, void* kv, const int64_t* slots, int n,
                        int64_t capacity, cudaStream_t stream, int restore) {
    if (!pages || !kv || !slots || n <= 0 || capacity <= 0 ||
        (uintptr_t(pages) | uintptr_t(kv)) % 16 || uintptr_t(slots) % 8)
        return int(cudaErrorInvalidValue);
    if (restore)
        move_tokens<true><<<n,128,0,stream>>>((uint4*)pages, (uint4*)kv, slots, n, capacity);
    else
        move_tokens<false><<<n,128,0,stream>>>((uint4*)pages, (uint4*)kv, slots, n, capacity);
    return int(cudaGetLastError());
}
