// Full, bottom-right causal attention for Qwen2 on A100.
// Uses FlashInfer 0.6.14 primitives (Apache 2.0) for the matrix operations,
// online softmax, normalization and output. All operands stay in the arena.
#include <flashinfer/attention/prefill.cuh>
#include <cfloat>

namespace dkv_dense {
using namespace flashinfer;
using BF = nv_bfloat16;

struct Params {
  uint32_t qo_len, kv_len;
  float sm_scale;
  int32_t window_left;
  __device__ __host__ uint32_t get_qo_len(uint32_t) const {return qo_len;}
  __device__ __host__ uint32_t get_kv_len(uint32_t) const {return kv_len;}
};

using Standard = DefaultAttention<false, false, false, false>;
using KT = KernelTraits<MaskMode::kCausal,128,2,4,8,8,4,1,PosEncodingMode::kNone,
                        BF,BF,BF,float,int32_t,Standard>;
using Buffer = smem_t<KT::SWIZZLE_MODE_KV>;

enum class Layout { Dense, Aligned, Paged };

// The persistent NHD pages are never reordered. Every 64-key tile has
// four 16-token page rows. Within each row each warp copies 4 tokens.
template<Layout L, bool V>
__device__ __forceinline__ void load(Buffer& buf, uint32_t write, BF*& input,
                                    uint32_t i, uint32_t n, const int32_t* ids) {
  constexpr auto fill = V ? SharedMemFillMode::kFillZero : SharedMemFillMode::kNoFill;
  if constexpr (L == Layout::Dense) {
    produce_kv<V,fill,KT>(buf,&write,&input,1024,i,n,threadIdx);
  } else if constexpr (L == Layout::Aligned) {
    // n is a multiple of 64. Keep the speculative final load in bounds
    // by repeating the last complete tile. The extra data is not consumed.
#pragma unroll
    for (int b=0; b<4; ++b) {
#pragma unroll
      for (int a=0; a<2; ++a) {
        uint32_t dest=__cvta_generic_to_shared(buf.base+write+b*256+a*8);
        const BF* src=input+b*16*1024+a*64;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(dest), "l"(src) : "memory");
      }
    }
    input+=(i+64<n ? 64*1024 : 0);
  } else {
    // A warp reads a single physical 16-token page per tile. The lane
    // group controls the token within the page, independently of page ID.
    uint32_t id=ids[min(i,n-64)/16+threadIdx.y];
    BF* base=input+size_t(id)*16384;
#pragma unroll
    for (uint32_t b=0; b<4; ++b) {
#pragma unroll
      for (uint32_t a=0; a<2; ++a) {
        uint32_t dest=__cvta_generic_to_shared(buf.base+(write^((b&1)*4))+b*64+a*8);
        const BF* src=base+b*4096+a*64;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(dest), "l"(src) : "memory");
      }
    }
  }
  cp_async::commit_group();
}

template<Layout L>
__global__ __launch_bounds__(128) void forward(BF* __restrict__ q, BF* __restrict__ kv,
    BF* __restrict__ out, const __grid_constant__ Params p, uint32_t qstride,
    const __grid_constant__ uint_fastdiv group, const int32_t* ids) {
  extern __shared__ uint8_t smem[];
  auto& storage = *reinterpret_cast<KT::SharedStorage*>(smem);
  Buffer qs(storage.q_smem), ks(storage.k_smem), vs(storage.v_smem);
  const uint32_t lane=threadIdx.x, warp=threadIdx.y, h=blockIdx.z;
  // Schedule longer causal tiles first. Each query token owns 7 packed rows.
  const uint32_t bx=gridDim.x-1-blockIdx.x;
  const uint32_t pos=bx*128+warp*32;
  const uint32_t n=p.kv_len, t=p.qo_len, past=n-t;
  const uint32_t limit=min(n,past+((bx+1)*128+6)/7);
  const uint32_t aligned=(past+bx*128/7)/64*64;
  uint32_t qr=qs.get_permuted_offset<16>(warp*32+lane%16,lane/16);
  uint32_t kr=ks.get_permuted_offset<16>(8*(lane/16)+lane%8,(lane%16)/8);
  uint32_t vr=vs.get_permuted_offset<16>(lane%16,lane/16);
  uint32_t kw=ks.get_permuted_offset<16>(warp*(L==Layout::Paged?16:4)+lane/8,lane%8);
  uint32_t vw=vs.get_permuted_offset<16>(warp*(L==Layout::Paged?16:4)+lane/8,lane%8);
  BF* k=kv+(warp*(L==Layout::Paged?0:4)+lane/8)*1024+h*256+(lane%8)*8;
  BF* v=k+128;
  float acc[2][8][8], m[2][2], d[2][2];
  Standard variant(p,0,smem);
  init_states<KT>(variant,acc,m,d);
  // All valid causal rows have at least one visible key. Use an empty
  // accumulator, including when all real logits fall below -50000.
#pragma unroll
  for (int x=0; x<2; ++x) {
#pragma unroll
    for (int y=0; y<2; ++y) {
      m[x][y]=-FLT_MAX;
      d[x][y]=0.f;
    }
  }
  load_q_global_smem<KT>(pos,t,q+h*7*128,qstride,128,group,&qs,threadIdx);
  cp_async::commit_group();
  load<L,false>(ks,kw,k,0,n,ids);
  load<L,true>(vs,vw,v,0,n,ids);

#pragma unroll 1
  for (uint32_t j=0; j<limit; j+=64) {
    float score[2][4][8];
    cp_async::wait_group<1>();
    __syncthreads();
    compute_qk<KT>(&qs,&qr,&ks,&kr,nullptr,lane,score);
    if (j>=aligned) {
      // k <= past + floor(row / 7). The explicit n bound covers padding.
#pragma unroll
      for (int mq=0; mq<2; ++mq) {
#pragma unroll
        for (int mk=0; mk<4; ++mk) {
#pragma unroll
          for (int r=0; r<8; ++r) {
            uint32_t col=j+mk*16+2*(lane%4)+8*(r/4)+r%2;
            uint32_t row=pos+mq*16+lane/4+8*((r%4)/2);
            if ((L==Layout::Dense && col>=n) || col*7>past*7+row) score[mq][mk][r]=-FLT_MAX;
          }
        }
      }
    }
    // For aligned tiles the QK barrier also makes the current V visible.
    // Refill K while updating the online softmax. All paths do the same
    // MMA and FP32 reductions, in the original order.
    if constexpr (L != Layout::Dense) cp_async::wait_group<0>();
    __syncthreads();
    load<L,false>(ks,kw,k,j+64,n,ids);
    if constexpr (L == Layout::Dense) cp_async::wait_group<1>();
    update_mdo_states<KT>(variant,score,acc,m,d);
    if constexpr (L == Layout::Dense) __syncthreads();
    compute_sfm_v<KT>(&vs,&vr,nullptr,lane,score,acc,d);
    __syncthreads();
    load<L,true>(vs,vw,v,j+64,n,ids);
  }
  cp_async::wait_group<0>();
  __syncthreads();
  // No LSE is exported. Standard uses the final maximum only to
  // distinguish empty rows. Even -50000 is a legal, nonempty maximum.
#pragma unroll
  for (int x=0; x<2; ++x) {
#pragma unroll
    for (int y=0; y<2; ++y) m[x][y]=0.f;
  }
  transform_output<KT,Params>(p,variant,acc,m,d,0,0,pos,warp,lane,h,group);
  write_o_reg_gmem<KT>(acc,&qs,out+h*7*128,pos,t,28*128,128,group,threadIdx);
}

template<Layout L>
int launch(BF* q, BF* kv, BF* out, uint32_t t, uint32_t n, uint32_t stride,
           float scale, cudaStream_t stream, const int32_t* ids) {
  if (n<t || t<128 || n>262144 || (stride!=3584 && stride!=4608)
      || (L!=Layout::Dense && n%64) || (L==Layout::Paged && !ids))
    return cudaErrorInvalidValue;
  Params p={t,n,scale,-1};
  constexpr int bytes=sizeof(KT::SharedStorage);
  auto e=cudaFuncSetAttribute(forward<L>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
  if (e) return e;
  forward<L><<<dim3((t*7+127)/128,1,4),dim3(32,4),bytes,stream>>>(
      q,kv,out,p,stride,uint_fastdiv(7),ids);
  return cudaGetLastError();
}
}  // namespace dkv_dense

extern "C" int prefill(nv_bfloat16* q, nv_bfloat16* kv, nv_bfloat16* out, uint32_t t,
                       uint32_t n, uint32_t stride, float scale, cudaStream_t stream) {
  using namespace dkv_dense;
  return launch<Layout::Dense>(q,kv,out,t,n,stride,scale,stream,nullptr);
}

extern "C" int prefill_aligned(nv_bfloat16* q, nv_bfloat16* kv, nv_bfloat16* out, uint32_t t,
                                uint32_t n, uint32_t stride, float scale, cudaStream_t stream) {
  using namespace dkv_dense;
  return launch<Layout::Aligned>(q,kv,out,t,n,stride,scale,stream,nullptr);
}

extern "C" int prefill_pages(nv_bfloat16* q, nv_bfloat16* kv, nv_bfloat16* out, uint32_t t,
                             uint32_t n, uint32_t stride, float scale, cudaStream_t stream,
                             const int32_t* ids) {
  using namespace dkv_dense;
  return launch<Layout::Paged>(q,kv,out,t,n,stride,scale,stream,ids);
}
