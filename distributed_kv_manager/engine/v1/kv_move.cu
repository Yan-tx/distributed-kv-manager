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

// A partial page permutation is decomposed on the host into two rounds of
// disjoint transpositions. Each CTA has exclusive ownership of both pages.
__global__ void swap_pages(uint4 *base, const int2 *pairs, int nblocks) {
    const int2 pair = pairs[blockIdx.x];
    if (pair.x < 0 || pair.x >= nblocks || pair.y < 0 || pair.y >= nblocks) {
        asm volatile("trap;");
        return;
    }
    const int64_t layer = (int64_t)blockIdx.y * nblocks;
    uint4 *a = base + (layer + pair.x) * 2048;
    uint4 *b = base + (layer + pair.y) * 2048;
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) {
        const uint4 x = a[i], y = b[i];
        a[i] = y;
        b[i] = x;
    }
}
extern "C" int dkv_swap(void *base, const int2 *pairs, int n, int nblocks,
                        int layers, cudaStream_t stream) {
    if (!base || !pairs || n <= 0 || n > nblocks/2 || layers != 28 ||
        uintptr_t(base) % 16 || uintptr_t(pairs) % 8)
        return int(cudaErrorInvalidValue);
    swap_pages<<<dim3(n,layers),256,0,stream>>>((uint4*)base,pairs,nblocks);
    return int(cudaGetLastError());
}

// A copy batch has distinct destinations and no writer aliases any reader.
__global__ void fanout(uint4 *base, const int2 *pairs, int nblocks) {
    const int2 pair = pairs[blockIdx.x];
    if (pair.x < 0 || pair.x >= nblocks || pair.y < 0 || pair.y >= nblocks) {
        asm volatile("trap;");
        return;
    }
    const int64_t layer = (int64_t)blockIdx.y * nblocks;
    const uint4 *src = base + (layer + pair.x) * 2048;
    uint4 *dst = base + (layer + pair.y) * 2048;
    #pragma unroll
    for (int i = threadIdx.x; i < 2048; i += 256) dst[i] = src[i];
}
extern "C" int dkv_fanout(void *base, const int2 *pairs, int n, int nblocks,
                          int layers, cudaStream_t stream) {
    if (!base || !pairs || n <= 0 || n > nblocks || layers != 28 ||
        uintptr_t(base) % 16 || uintptr_t(pairs) % 8)
        return int(cudaErrorInvalidValue);
    fanout<<<dim3(n,layers),256,0,stream>>>((uint4*)base,pairs,nblocks);
    return int(cudaGetLastError());
}
