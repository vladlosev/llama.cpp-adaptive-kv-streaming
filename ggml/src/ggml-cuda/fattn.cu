#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"
#include "kv-stream-attention-dispatch.h"
#include "kv-stream-dispatch.cuh"
#include "kv-stream-pages-dispatch.cuh"
#include "kv-stream-runtime.cuh"
#include "fattn-plan-cache.h"
#include "../ggml-kv-stream-device.h"
#include "../ggml-kv-stream-pages.h"
#include "../ggml-backend-execution.h"
#include "scratch-plan.h"

namespace {
struct fattn_workspace_query {
    ggml_backend_operator_workspace plan;
    bool complete=false,valid=false;
};
thread_local fattn_workspace_query * fattn_query=nullptr;
}

bool ggml_cuda_fattn_workspace_query_launch(ggml_backend_cuda_context & ctx,const ggml_tensor * dst,
        fattn_kernel_t kernel,int threads,size_t shared_bytes,int batch,int value_width,
        int columns,int head_columns,bool stream_k,bool sparse,bool async_kv_preload) {
    if (!fattn_query) return false;
    auto & query=*fattn_query;query.complete=true;
    const auto describe=[&](ggml_backend_operator_workspace & output) {
        const auto * q=dst->src[0];const auto * k=dst->src[1];const auto * v=dst->src[2];
        const auto * mask=dst->src[3];const auto * kv_rows=dst->src[5];
        const bool bias_indexed=ggml_flash_attn_ext_bias_is_indexed(dst);
        size_t elements;
        for (auto * tensor : {q,k,v,dst}) if (!ggml_cuda_operator_elements(tensor,elements)) return false;
        if (!kernel || threads<=0 || batch<=0 || columns<=0 || head_columns<=0 || value_width<=0 ||
                q->ne[2]%k->ne[2] || k->ne[1]!=v->ne[1] || (sparse && kv_rows)) return false;
        const auto & device=ggml_cuda_info().devices[ctx.device];
        int occupancy=0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy,kernel,threads,shared_bytes)!=cudaSuccess ||
                occupancy<=0 || occupancy>32 || device.nsm<=0 || device.nsm>1024) return false;
        const int64_t tiles_x=(q->ne[1]+columns-1)/columns;
        const int64_t ratio=q->ne[2]/k->ne[2];
        const int64_t tiles_z=(ratio+head_columns-1)/head_columns;
        size_t tiles=size_t(tiles_x);
        for (int64_t factor : {tiles_z,k->ne[2],q->ne[3]}) if (!ggml_cuda_operator_product(tiles,size_t(factor))) return false;
        if (!tiles || tiles>INT32_MAX) return false;
        ggml_backend_operator_workspace next;
        int64_t visible=kv_rows ? kv_rows->ne[0] : k->ne[1];
        if (sparse) {
            const int64_t per_query=ggml_get_op_params_i32(dst,4);
            if (!mask || per_query<=0 || per_query>INT32_MAX/columns) return false;
            visible=std::min(visible,int64_t(columns)*per_query);
            size_t lists=size_t(tiles_x),indices=size_t(visible)+1;
            if (!ggml_cuda_operator_product(lists,size_t(mask->ne[3])) ||
                    !ggml_cuda_operator_product(indices,lists) || !ggml_cuda_operator_product(indices,sizeof(int)) ||
                    !ggml_backend_operator_workspace_add(next,indices)) return false;
        }
        const bool scan=!bias_indexed && !sparse && mask && mask->ne[2] == 1 && mask->ne[1]/columns >= tiles_x &&
            visible%FATTN_KQ_STRIDE==0 && (q->ne[1]>=1024 || q->ne[3]>1 || kv_rows);
        if (scan) {
            size_t bytes=size_t(tiles_x);
            if (!ggml_cuda_operator_product(bytes,size_t(q->ne[3])) || !ggml_cuda_operator_product(bytes,sizeof(int)) ||
                    !ggml_backend_operator_workspace_add(next,bytes)) return false;
        }
        const int64_t tiles_kv=(visible+batch-1)/batch;
        if (!tiles_kv || tiles_kv>INT32_MAX || tiles>size_t(INT32_MAX)/size_t(tiles_kv)) return false;
        if (stream_k) {
            const bool whole=GGML_CUDA_CC_IS_NVIDIA(device.cc) && device.cc==GGML_CUDA_CC_GB10 && async_kv_preload && scan;
            const bool force=(GGML_CUDA_CC_IS_NVIDIA(device.cc) && device.cc>=GGML_CUDA_CC_ADA_LOVELACE) ||
                (amd_wmma_available(device.cc) && q->ne[0]==64);
            ggml_cuda_fattn_stream_k_plan plan;
            if (!ggml_cuda_fattn_stream_k_plan_make(tiles,tiles_kv,int64_t(occupancy)*device.nsm,force,whole,plan)) return false;
            if (plan.needs_fixup) {
                size_t bytes=size_t(plan.blocks);
                for (size_t factor : {size_t(columns),size_t(head_columns),size_t(2+value_width/2),sizeof(float2)})
                    if (!ggml_cuda_operator_product(bytes,factor)) return false;
                if (!ggml_backend_operator_workspace_add(next,bytes)) return false;
            }
        } else {
            int64_t parallel=std::min<int64_t>(occupancy,tiles_kv),best_waves=0,best_efficiency=0;
            const int64_t wave=int64_t(device.nsm)*occupancy;
            for (int64_t candidate=parallel;candidate<=tiles_kv;++candidate) {
                const int64_t blocks=int64_t(tiles)*candidate,waves=(blocks+wave-1)/wave;
                const int64_t efficiency=100*blocks/(waves*wave);
                if (best_efficiency>=95 && waves>best_waves) break;
                if (efficiency>best_efficiency) {best_waves=waves;best_efficiency=efficiency;parallel=candidate;}
            }
            if (parallel>1) {
                size_t payload=size_t(parallel),metadata=size_t(parallel);
                for (int i=0;i<GGML_MAX_DIMS;++i) if (!ggml_cuda_operator_product(payload,size_t(dst->ne[i]))) return false;
                for (int i=1;i<GGML_MAX_DIMS;++i) if (!ggml_cuda_operator_product(metadata,size_t(dst->ne[i]))) return false;
                if (!ggml_cuda_operator_product(payload,sizeof(float)) || !ggml_cuda_operator_product(metadata,sizeof(float2)) ||
                        !ggml_backend_operator_workspace_add(next,payload) || !ggml_backend_operator_workspace_add(next,metadata)) return false;
            }
        }
        output=next;return true;
    };
    query.valid=describe(query.plan);
    return true;
}

bool ggml_cuda_flash_attn_ext_workspace_plan(ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,ggml_backend_operator_workspace & output) {
    if (fattn_query || !dst || dst->op!=GGML_OP_FLASH_ATTN_EXT || dst->type!=GGML_TYPE_F32 ||
            !dst->src[0] || !dst->src[1] || !dst->src[2]) return false;
    const auto * q=dst->src[0];const auto * k=dst->src[1];const auto * v=dst->src[2];
    size_t elements;
    for (const auto * tensor : {q,k,v,dst}) if (!ggml_cuda_operator_elements(tensor,elements) ||
            tensor->nb[0]!=ggml_type_size(tensor->type)) return false;
    if (q->type!=GGML_TYPE_F32 || q->ne[0]!=k->ne[0] || k->ne[1]!=v->ne[1] ||
            k->ne[2]!=v->ne[2] || q->ne[2]%k->ne[2] || q->ne[3]!=k->ne[3] || k->ne[3]!=v->ne[3] ||
            dst->ne[0]!=v->ne[0] || dst->ne[1]!=q->ne[2] || dst->ne[2]!=q->ne[1] || dst->ne[3]!=q->ne[3] ||
            !ggml_cuda_flash_attn_ext_supported(ctx.device,dst)) return false;
    fattn_workspace_query query;
    struct query_guard {
        explicit query_guard(fattn_workspace_query & query) { fattn_query=&query; }
        ~query_guard() { fattn_query=nullptr; }
    } guard(query);
    ggml_cuda_flash_attn_ext(ctx,const_cast<ggml_tensor *>(dst));
    if (!query.complete || !query.valid) return false;
    output=query.plan;return true;
}

template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_to_KV_max(
        const half2 * mask_ptr, int * KV_max_ptr, const int ne30, const int64_t s31, const uint3 ne33, const int64_t s33) {
    const half2 * GGML_CUDA_RESTRICT mask   = mask_ptr;
    int         * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;

    mask += fastmodulo(sequence, ne33)*s33 + jt*ncols1*s31;

    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 1;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    int KV_max_sj = (ne30 - 1) * FATTN_KQ_STRIDE;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        int all_inf = 1;

#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
            const float2 tmp = __half22float2(mask[j*s31 + KV_max_sj/2 + tid]);
            all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
        }

        all_inf = warp_reduce_all(all_inf);
        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = all_inf;
        }
        __syncthreads();
        all_inf = buf_iw[tid % WARP_SIZE];
        __syncthreads();
        all_inf = warp_reduce_all(all_inf);

        if (!all_inf) {
            break;
        }
    }

    // If the break in the loop was not triggered, KV_max_sj is now -FATTN_KQ_STRIDE.
    // If the break was triggered it's the lower edge of the tile with the first non-masked values.
    // In either case, walk back the decrementation by FATTN_KQ_STRIDE.
    KV_max_sj += FATTN_KQ_STRIDE;

    if (threadIdx.x != 0) {
        return;
    }

    KV_max[sequence*ne31 + jt] = KV_max_sj;
}

template <int ncols1>
void launch_fattn_mask_to_KV_max(const ggml_cuda_kernel_launch_params & params, const half2 * mask, int * KV_max, int iter_k, int64_t s31, uint3 ne33, int64_t s33) {
    ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, params, mask, KV_max, iter_k, s31, ne33, s33);
}

#define DECL_FATTN_MASK(ncols1) \
    template void launch_fattn_mask_to_KV_max<ncols1>(const ggml_cuda_kernel_launch_params &, const half2 *, int *, int, int64_t, uint3, int64_t)

DECL_FATTN_MASK(1);
DECL_FATTN_MASK(2);
DECL_FATTN_MASK(4);
DECL_FATTN_MASK(8);
DECL_FATTN_MASK(16);
DECL_FATTN_MASK(32);
DECL_FATTN_MASK(64);

#undef DECL_FATTN_MASK

template<int D> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_combine_results(
        const float  * VKQ_parts_ptr,
        const float2 * VKQ_meta_ptr,
        float * dst_ptr,
        const int parallel_blocks) {
    ggml_cuda_pdl_lc();
    const float  * GGML_CUDA_RESTRICT VKQ_parts = VKQ_parts_ptr;
    const float2 * GGML_CUDA_RESTRICT VKQ_meta  = VKQ_meta_ptr;
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    // Dimension 0: threadIdx.x
    // Dimension 1: blockIdx.x
    // Dimension 2: blockIdx.y
    // Dimension 3: blockIdx.z
    // Memory layout is permuted with [0, 2, 1, 3]

    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int j_dst_unrolled = (sequence*ne01 + col)*ne02 + head;

    VKQ_parts += j_dst_unrolled * parallel_blocks*D;
    VKQ_meta  += j_dst_unrolled * parallel_blocks;
    dst       += j_dst_unrolled *                 D;

    const int tid = threadIdx.x;
    __builtin_assume(tid < D);

    extern __shared__ float2 meta[];
    ggml_cuda_pdl_sync();
    for (int i = tid; i < 2*parallel_blocks; i += D) {
        ((float *) meta)[i] = ((const float *)VKQ_meta) [i];
    }

    __syncthreads();

    float kqmax = meta[0].x;
    for (int l = 1; l < parallel_blocks; ++l) {
        kqmax = max(kqmax, meta[l].x);
    }

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
#if defined(GCN) || defined(CDNA)
    // compute the scales once in shared memory, the unrolled loop then needs few registers and keeps the occupancy
    __syncthreads();
    for (int l = tid; l < parallel_blocks; l += D) {
        meta[l].x = expf(meta[l].x - kqmax);
    }
    __syncthreads();
#pragma unroll 4
    for (int l = 0; l < parallel_blocks; ++l) {
        VKQ_denominator += meta[l].x * meta[l].y;
    }
#pragma unroll 8
    for (int l = 0; l < parallel_blocks; ++l) {
        VKQ_numerator += meta[l].x * VKQ_parts[(int64_t) l*D + tid];
    }
#else
#ifdef GGML_USE_HIP
#pragma unroll 8
#endif // GGML_USE_HIP
    for (int l = 0; l < parallel_blocks; ++l) {
        const float KQ_max_scale = expf(meta[l].x - kqmax);

        VKQ_numerator   += KQ_max_scale * VKQ_parts[l*D + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }
#endif // defined(GCN) || defined(CDNA)

    dst[tid] = fattn_normalize(VKQ_numerator, VKQ_denominator);
}

template <int DV>
void launch_fattn_combine_results(const ggml_cuda_kernel_launch_params & params, const float * parts, const float2 * meta, float * dst, int parallel_blocks) {
    ggml_cuda_kernel_launch(flash_attn_combine_results<DV>, params, parts, meta, dst, parallel_blocks);
}

template <int DV>
const void * ggml_cuda_fattn_combine_results_kernel() {
    return (const void *) flash_attn_combine_results<DV>;
}

#define DECL_FATTN_COMBINE(DV) \
    template void launch_fattn_combine_results<DV>(const ggml_cuda_kernel_launch_params &, const float *, const float2 *, float *, int); \
    template const void * ggml_cuda_fattn_combine_results_kernel<DV>()

DECL_FATTN_COMBINE(40);
DECL_FATTN_COMBINE(64);
DECL_FATTN_COMBINE(72);
DECL_FATTN_COMBINE(80);
DECL_FATTN_COMBINE(96);
DECL_FATTN_COMBINE(112);
DECL_FATTN_COMBINE(128);
DECL_FATTN_COMBINE(256);
DECL_FATTN_COMBINE(512);

#undef DECL_FATTN_COMBINE

#if !defined(GGML_USE_MUSA)

// columns per thread and pass of flash_attn_mask_to_sparse_indices, fewer for 8 queries to limit the registers for the loads
static constexpr __host__ __device__ int flash_attn_mask_to_sparse_indices_cpt(const int ncols1) {
    return ncols1 == 1 ? 64 : 16;
}

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
// coalesced loads of 8 columns, a thread then compacts cpt contiguous columns
// aligned: ne30, s31, s33 are multiples of 8 and the mask is 16 byte aligned, else the 8 columns are loaded one by one
template <int ncols1, bool oob, bool aligned, int nthreads>
__launch_bounds__(nthreads, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = nthreads/warp_size;
    constexpr int cpt       = flash_attn_mask_to_sparse_indices_cpt(ncols1);
    constexpr int nload     = cpt/8;
    using sel_t = std::conditional_t<nload == 8, uint64_t, std::conditional_t<nload == 4, uint32_t, uint16_t>>;
    static_assert(nload == 8 || nload == 4 || nload == 2, "bad nload");

    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_counts[nwarps];
    // one byte per 8 columns: bit e is set if column 8*c + e is selected
    __shared__ __align__(8) uint8_t sel_lds[nthreads*nload];

    int row_count = 0;
    for (int i0 = 0; i0 < ne30; i0 += nthreads*cpt) {
        // -inf has all exponent bits set, as does any other non-finite value
        int4 tmp[ncols1][nload];
#pragma unroll
        for (int q = 0; q < ncols1; ++q) {
#pragma unroll
            for (int l = 0; l < nload; ++l) {
                const int i = i0 + 8*(l*nthreads + tid);
                tmp[q][l] = make_int4(0x7c007c00, 0x7c007c00, 0x7c007c00, 0x7c007c00);
                if (oob && q >= q1 - q0) {
                    continue;
                }
                if constexpr (aligned) {
                    if (i < ne30) {
                        ggml_cuda_memcpy_1<16>(&tmp[q][l], mask + q*s31 + i);
                    }
                } else {
                    __align__(16) half h[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        h[e] = i + e < ne30 ? mask[q*s31 + i + e] : __ushort_as_half(0x7c00);
                    }
                    ggml_cuda_memcpy_1<16>(&tmp[q][l], h);
                }
            }
        }
#pragma unroll
        for (int l = 0; l < nload; ++l) {
            uint32_t sel_l = 0;
#pragma unroll
            for (int q = 0; q < ncols1; ++q) {
                const int w[4] = {tmp[q][l].x, tmp[q][l].y, tmp[q][l].z, tmp[q][l].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sel_l |= uint32_t((w[k] & 0x00007c00) != 0x00007c00) << (2*k + 0);
                    sel_l |= uint32_t((w[k] & 0x7c000000) != 0x7c000000) << (2*k + 1);
                }
            }
            sel_lds[l*nthreads + tid] = sel_l;
        }
        __syncthreads();

        const int i_t = i0 + tid*cpt;
        sel_t sel_bits;
        memcpy(&sel_bits, sel_lds + tid*nload, sizeof(sel_bits));
        uint64_t sel = sel_bits;

        const int cnt  = __popcll(sel);
        const int incl = warp_prefix_inclusive_sum<int, warp_size>(cnt);
        if (lane == warp_size - 1) {
            warp_counts[warp] = incl;
        }
        __syncthreads();

        int dst   = row_count + incl - cnt;
        int total = 0;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            const int c = warp_counts[w];
            dst   += w < warp ? c : 0;
            total += c;
        }
        while (sel != 0 && dst < n_kv_max) {
            indices[dst++] = i_t + __ffsll((unsigned long long) sel) - 1;
            sel &= sel - 1;
        }
        row_count += total;
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += nthreads) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}

template <bool aligned, int nthreads>
static void launch_mask_to_sparse_indices(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, const int32_t n_queries, const int32_t ncols1, const int32_t n_kv_max,
        const int64_t s31, const int64_t s33, const dim3 blocks_num, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, dim3(nthreads, 1, 1), 0, stream);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false, aligned, nthreads> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true,  aligned, nthreads> :
                                             flash_attn_mask_to_sparse_indices<8, false, aligned, nthreads>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
}

template <bool aligned>
static void launch_mask_to_sparse_indices(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, const int32_t n_queries, const int32_t ncols1, const int32_t n_kv_max,
        const int64_t s31, const int64_t s33, const dim3 blocks_num, cudaStream_t stream) {
    // the smallest block that scans the row in one pass
    const int64_t cpt = flash_attn_mask_to_sparse_indices_cpt(ncols1);
    if (mask->ne[0] <= 256*cpt) {
        launch_mask_to_sparse_indices<aligned, 256>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else if (mask->ne[0] <= 512*cpt) {
        launch_mask_to_sparse_indices<aligned, 512>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else {
        launch_mask_to_sparse_indices<aligned, 1024>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    }
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);

    if (mask->ne[0] % 8 == 0 && s31 % 8 == 0 && s33 % 8 == 0 && (uintptr_t) mask->data % 16 == 0) {
        launch_mask_to_sparse_indices<true>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else {
        launch_mask_to_sparse_indices<false>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    }
#endif // !defined(GGML_USE_MUSA)
}

#ifdef GGML_USE_HIP
bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv = K->ne[1];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // the sparse tile variants are compiled without logit softcap, see ggml_cuda_flash_attn_ext_tile_may_use_sparse
    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || dst->src[5] || n_kv_max <= 0 || max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    // CDNA and RDNA: the cost of the sparse kernel grows with the number of gathered rows nq*n_kv_max,
    // the break even depends on the fraction of selected positions n_kv_max/n_kv. Tuned on gfx908, gfx1100 and gfx1201.
    const int64_t n_gather = Q->ne[1]*int64_t(n_kv_max);
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (4*int64_t(n_kv_max) > n_kv) {
            return 2*n_gather <= n_kv;
        }
        return n_gather <= (8*int64_t(n_kv_max) > n_kv ? 4 : 8)*n_kv;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3(cc)) {
        if (2*int64_t(n_kv_max) > n_kv) {
            return false;
        }
        return 4*int64_t(n_kv_max) > n_kv ? n_gather <= 4*n_kv : true;
    }
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        if (2*int64_t(n_kv_max) > n_kv) {
            return false;
        }
        if (4*int64_t(n_kv_max) > n_kv) {
            return n_gather <= n_kv;
        }
        return 8*int64_t(n_kv_max) > n_kv ? n_gather <= 2*n_kv : true;
    }

    if (GGML_CUDA_CC_IS_GCN(cc)) {
        // Sparse compaction is not beneficial when the selected positions exceed 25% of the KV cache.
        if (n_kv_max > n_kv/4) {
            return false;
        }

        const int gqa_ratio = Q->ne[2] / K->ne[2];

        if (DKQ == 72 && DV == 72) {
            return n_kv >= 8192;
        }
        if (DKQ == 80 && DV == 80) {
            return n_kv >= 16384;
        }
        if (DKQ == 96 && DV == 96) {
            return n_kv >= 16384;
        }
        if (DKQ == 112 && DV == 112) {
            return n_kv >= 16384;
        }
        if (DKQ == 128 && DV == 128) {
            return n_kv >= 8192;
        }
        if (DKQ == 192 && DV == 128) {
            return n_kv >= 16384;
        }
        if (DKQ == 256 && DV == 256) {
            if (gqa_ratio == 2) {
                return (n_kv_max <= DKQ && n_kv >= 16384) ||
                       (n_kv >= 32768 && (Q->ne[1] == 1 || n_kv_max <= 2*DKQ));
            }
            return n_kv >= 4096 && (Q->ne[1] == 1 || n_kv_max < n_kv/8);
        }
        if (DKQ == 320 && DV == 256) {
            return n_kv >= 65536 && gqa_ratio >= 64;
        }
        if (DKQ == 512 && DV == 512) {
            return n_kv >= 16384 && gqa_ratio >= 16;
        }
        if (DKQ == 576 && DV == 512) {
            return n_kv >= 32768 && gqa_ratio >= 32;
        }
    }

    return false;
}
#endif // GGML_USE_HIP

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)) && dst->src[5] == nullptr &&
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max);
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!(has_wide_sparse && Q->ne[1] > 32/ncols2) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2, type_K, type_V>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
}

static int ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head, an indexed bias is read per Q head (grouping it is slower on RDNA3)
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0 &&
        !(ggml_flash_attn_ext_bias_is_indexed(dst) && GGML_CUDA_CC_IS_RDNA3(cc));
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }
    // on Ampere and newer the bias bins of grouped Q heads are staged in shared memory with 16 byte copies
    if (ggml_flash_attn_ext_bias_is_indexed(dst) && cp_async_available(cc) && ((uintptr_t) dst->src[7]->data) % 16 != 0) {
        use_gqa_opt = false;
    }

    if (!use_gqa_opt) {
        return 1;
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 192) ? 16 : 8);

    // On Volta and RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask:
    if (cc == GGML_CUDA_CC_VOLTA || (amd_wmma_available(cc) && gqa_ratio % 2 == 0)) {
        int ncols2 = 1;
        while (gqa_ratio % (2*ncols2) == 0 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
        return ncols2;
    }

    int ncols2 = 1;
    while (gqa_ratio > ncols2 && ncols2 < ncols2_max) {
        ncols2 *= 2;
    }
    return ncols2;
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    switch (ncols2) {
        case 8:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8, type_K, type_V>(ctx, dst);
            break;
        case 4:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4, type_K, type_V>(ctx, dst);
            break;
        case 2:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2, type_K, type_V>(ctx, dst);
            break;
        case 1:
            if constexpr (DKQ <= 256) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40, type_K, type_V>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64, type_K, type_V>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72, type_K, type_V>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80, type_K, type_V>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96, type_K, type_V>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112, type_K, type_V>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, type_K, type_V>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16, type_K, type_V>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8, type_K, type_V>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, type_K, type_V>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32, type_K, type_V>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512, type_K, type_V>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4, type_K, type_V>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)

    return nullptr;
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}


#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
namespace {
struct mma_span_launch {
    dim3 blocks;
    int ncols1 = 0;
    int ncols2 = 0;
    int ntiles_x = 0;
    int ntiles_z_gqa = 0;
    int ntiles_dst = 0;
    int ntiles_kv = 0;
    int gqa_ratio = 0;
    int native_blocks_limit = 0;
    size_t shared_bytes = 0;
    size_t static_shared_bytes = 0;
    size_t span_shared_offset = 0;
    size_t descriptor_bytes = 0;
    size_t fixup_bytes = 0;
    size_t state_offset = 0;
    size_t block_map_offset = 0;
    size_t state_map_offset = 0;
    size_t state_map_entries = 0;
    bool state_per_block = false;
    size_t output_offset = 0;
    bool resumable = false;
    bool dense_strided = false;
    size_t bytes = 0;
};

static uint32_t mma_span_conversion_flags(const ggml_tensor * dst) {
    const auto * k=dst->src[1], * v=dst->src[2];
    return uint32_t(ggml_backend_execution_has_stock_conversion(dst) ?
        ((ggml_is_contiguously_allocated(k) ? 1 : 0)|(ggml_is_contiguously_allocated(v) ? 2 : 0)) :
        ((ggml_is_contiguous(k) ? 1 : 0)|(ggml_is_contiguous(v) ? 2 : 0)));
}

struct mma_cached_plan {
    mma_span_launch plan;
    fattn_kernel_t ordinary=nullptr;
    const void * spanned=nullptr;
    size_t native_shared_bytes=0;
};

// Reproduce stock Stream-K planning while accounting for descriptors in caller-owned scratch.
template<int DKQ, int DV>
static bool mma_span_launch_make_dimension(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst,
        size_t span_count, mma_span_launch & output, ggml_cuda_kv_stream_plan_status * failure,
        bool resumable, bool compact_mask = false) {
    using status = ggml_cuda_kv_stream_plan_status;
    if (dst && dst->src[5] && !dst->src[3]) {
        ggml_tensor logical{}, mask{};
        if (!ggml_backend_execution_mask_metadata(dst,logical,mask)) return false;
        logical.src[5]=nullptr;
        return mma_span_launch_make_dimension<DKQ,DV>(ctx,&logical,span_count,output,failure,resumable,true);
    }
    if (failure) *failure = status::unsupported_geometry;
    if (!dst || dst->op != GGML_OP_FLASH_ATTN_EXT || !span_count || span_count > 3 ||
            ggml_get_op_params_i32(dst,4) != 0) return false;
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];
    if (!q || !k || !v || !mask || dst->src[4] ||
            q->type != GGML_TYPE_F32 ||
            // Head-512 spans use the runtime kernel, which reuses native head-256 pair admission.
            !ggml_cuda_kv_stream_kernel(k->type,v->type,DKQ == 512 ? 256u : uint32_t(DKQ)) ||
            dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
            dst->ne[0] != DV || dst->ne[1] != q->ne[2] || dst->ne[2] != q->ne[1] || dst->ne[3] != 1 ||
            q->ne[0] != DKQ || v->ne[0] != DV ||
            k->ne[0] != DKQ || q->ne[1] < 1 || q->ne[1] > INT32_MAX ||
            k->ne[2] <= 0 || v->ne[2] != k->ne[2] || q->ne[2] <= 0 || q->ne[2] > 65535 ||
            q->ne[2]%k->ne[2] ||
            (q->ne[2]/k->ne[2] != 2 && q->ne[2]/k->ne[2] != 6 && q->ne[2]/k->ne[2] != 8 && q->ne[2]/k->ne[2] != 16) ||
            q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
            k->ne[1] != v->ne[1] || k->ne[1] <= 0 || k->ne[1] > INT_MAX ||
            mask->type != GGML_TYPE_F16 || mask->ne[0] < k->ne[1] ||
            mask->ne[1] < q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1) return false;
    if (q->ne[1] > INT32_MAX/(2*std::max(DKQ,DV))/q->ne[2]) return false;
    float params[3];
    memcpy(params,dst->op_params,sizeof(params));
    if (!std::isfinite(params[0]) || params[0] <= 0 || params[1] != 0 || params[2] != 0) return false;
    if (k->ne[1]%FATTN_KQ_STRIDE) return false;
    for (const auto * tensor : {q,k,v,mask}) {
        if (tensor->nb[1] > INT32_MAX || tensor->nb[2] > INT32_MAX || tensor->nb[3] > INT64_MAX) return false;
    }
    if (q->nb[3] > INT32_MAX) return false;
    for (const auto * tensor : {q,k,v,mask}) if (!ggml_is_quantized(tensor->type))
        for (int i=1;i<4;++i) if (tensor->nb[i]%16) return false;
    if (ggml_cuda_flash_attn_ext_kernel_family(ctx.device,dst) != ggml_cuda_kv_stream_kernel_family::mma) {
        if (failure) *failure=status::stock_unavailable;
        return false;
    }

    const int gqa_ratio = int(q->ne[2]/k->ne[2]);
    // Stock Blackwell uses eight columns for ratio six and masks the two padded heads.
    const int ncols2 = gqa_ratio > 4 ? 8 : 2;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!turing_mma_available(cc)) {
        if (failure) *failure = status::unsupported_device_features;
        return false;
    }
    const auto & device=ggml_cuda_info().devices[ctx.device];
    const int compiled_arch=ggml_cuda_highest_compiled_arch(cc);
    const bool dense_strided=ggml_cuda_kv_stream_mma_dense_strided(compact_mask || dst->src[5] != nullptr,mma_span_conversion_flags(dst));
    const ggml_cuda_fattn_plan_key cache_key{ctx.device,cc,compiled_arch,device.nsm,device.warp_size,device.smpbo,
        k->type,v->type,uint32_t(q->ne[2]),uint32_t(k->ne[2]),uint32_t(q->ne[1]),uint32_t(k->ne[1]),
        uint32_t(span_count),uint32_t(ggml_cuda_kv_stream_kernel_family::mma),resumable,dense_strided,
        uint32_t(k->ne[0]),uint32_t(v->ne[0])};
    static thread_local ggml_cuda_fattn_plan_cache<mma_cached_plan> cache;
    mma_cached_plan cached;
    if (cache.find(cache_key,cached)) {
        // Function attributes are mutable driver state, so reapply them even for prepared geometry.
        if (cudaFuncSetAttribute(cached.spanned,cudaFuncAttributeMaxDynamicSharedMemorySize,int(cached.plan.shared_bytes)) != cudaSuccess ||
                cudaFuncSetAttribute(cached.ordinary,cudaFuncAttributeMaxDynamicSharedMemorySize,int(cached.native_shared_bytes)) != cudaSuccess) {
            if (failure) *failure=status::unsupported_launch_resources;
            (void) cudaGetLastError();
            return false;
        }
        output=cached.plan;
        if (failure) *failure=status::success;
        return true;
    }
    const bool turing_only = compiled_arch == GGML_CUDA_CC_TURING;
    const int ncols1 = ggml_cuda_kv_stream_mma_ncols1(uint32_t(q->ne[1]), gqa_ratio, turing_only);
    if (!ncols1) return false;
    const int ncols = ncols1*ncols2;
    const int nthreads = ggml_cuda_fattn_mma_get_nthreads(DKQ,DV,ncols,cc);
    const int nbatch_fa = ggml_cuda_fattn_mma_get_nbatch_fa(DKQ,DV,ncols,cc);
    const int nbatch_K2 = ggml_cuda_fattn_mma_get_nbatch_K2(DKQ,DV,ncols,cc);
    const int nbatch_V2 = ggml_cuda_fattn_mma_get_nbatch_V2(DKQ,DV,ncols,cc);
    const int nbatch_combine = ggml_cuda_fattn_mma_get_nbatch_combine(DKQ,DV,ncols,cc);
    const bool q_in_reg = ggml_cuda_fattn_mma_get_Q_in_reg(DKQ,DV,ncols,cc);
    const int cols_per_warp = std::min(ncols,get_cols_per_warp(cc));
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const int nwarps = nthreads/warp_size;
    const int nstages = ggml_cuda_fattn_mma_get_nstages(DKQ,DV,ncols1,ncols2,cc);
    const bool swizzled = ggml_cuda_fattn_mma_get_swizzled(DKQ,DV,ncols,cc);
    const int stride_k = nbatch_K2+(swizzled ? 0 : 4), stride_v = nbatch_V2+(swizzled ? 0 : 4);
    const size_t shared_kv_one = size_t(nbatch_fa)*std::max(stride_k,stride_v)*sizeof(half2);
    const size_t shared_kv_two = size_t(nbatch_fa)*(stride_k+stride_v)*sizeof(half2);
    const size_t shared_kv = nstages <= 1 ? shared_kv_one : shared_kv_two;
    const size_t shared_q = size_t(ncols)*(DKQ/2+4)*sizeof(half2);
    const size_t shared_mask = size_t(ncols1)*(nbatch_fa/2+4)*sizeof(half2);
    const size_t shared_combine = size_t(nwarps)*cols_per_warp*(nbatch_combine+4)*sizeof(half2);

    mma_span_launch next;
    next.resumable=resumable;
    next.dense_strided=dense_strided;
    next.ncols1 = ncols1;
    next.ncols2 = ncols2;
    next.shared_bytes = std::max(shared_combine,q_in_reg ?
        std::max(shared_q,shared_kv+shared_mask) : shared_q+shared_kv+shared_mask);
    const size_t native_shared_bytes=next.shared_bytes;
    if (span_count <= 3) {
        next.span_shared_offset = (next.shared_bytes+15)/16*16;
        next.shared_bytes = next.span_shared_offset+3*sizeof(ggml_cuda_kv_span);
    }
    next.ntiles_x = ggml_cuda_kv_stream_mma_query_tiles(uint32_t(q->ne[1]), gqa_ratio, turing_only);
    next.gqa_ratio = int(q->ne[2]/k->ne[2]);
    next.ntiles_z_gqa = (next.gqa_ratio+ncols2-1)/ncols2;
    const int64_t ntiles_dst = int64_t(next.ntiles_x)*next.ntiles_z_gqa*k->ne[2];
    if (ntiles_dst > INT_MAX) {
        if (failure) *failure = status::overflow;
        return false;
    }
    next.ntiles_dst = int(ntiles_dst);
    next.ntiles_kv = int((int64_t(k->ne[1])+nbatch_fa-1)/nbatch_fa);
    if (int64_t(next.ntiles_kv)*next.ntiles_dst > INT_MAX) {
        if (failure) *failure = status::overflow;
        return false;
    }

    fattn_kernel_t ordinary = ncols1 == 1 ?
        flash_attn_ext_f16<DKQ,DV,1,8,false,false,false,false,GGML_TYPE_F16,GGML_TYPE_F16> : ncols1 == 2 ?
        flash_attn_ext_f16<DKQ,DV,2,8,false,false,false,false,GGML_TYPE_F16,GGML_TYPE_F16> :
        ncols1 == 4 ? (ncols2 == 8 ? flash_attn_ext_f16<DKQ,DV,4,8,false,false,false,false,GGML_TYPE_F16,GGML_TYPE_F16> :
            flash_attn_ext_f16<DKQ,DV,4,2,false,false,false,false,GGML_TYPE_F16,GGML_TYPE_F16>) :
        ncols2 == 8 ? flash_attn_ext_f16<DKQ,DV,8,8,false,false,false,false,GGML_TYPE_F16,GGML_TYPE_F16> :
            flash_attn_ext_f16<DKQ,DV,8,2,false,false,false,false,GGML_TYPE_F16,GGML_TYPE_F16>;
    const void * spanned = DKQ == 512 ? reinterpret_cast<const void *>(ggml_cuda_kv_stream_mma_runtime_kernel(
        k->type,v->type,uint32_t(ncols1),uint32_t(ncols2),resumable,next.dense_strided)) :
        reinterpret_cast<const void *>(ggml_cuda_kv_stream_mma_kernel(k->type,v->type,
            uint32_t(ncols1),uint32_t(ncols2),resumable,next.dense_strided,uint32_t(DKQ),uint32_t(DV)));
    if (!spanned) {
        if (failure) *failure=status::missing_streamed_implementation;
        return false;
    }
    cudaFuncAttributes attributes{};
    const auto attributes_status=cudaFuncGetAttributes(&attributes,spanned);
    if (attributes_status != cudaSuccess) {
        GGML_LOG_WARN("%s: failed to prepare CUDA span kernel: %s\n",__func__,cudaGetErrorString(attributes_status));
        if (failure) *failure=status::unsupported_launch_resources;
        (void) cudaGetLastError(); return false;
    }
    const auto limit=ggml_cuda_info().devices[ctx.device].smpbo;
    next.static_shared_bytes=attributes.sharedSizeBytes;
    if (next.static_shared_bytes > limit || next.shared_bytes > limit-next.static_shared_bytes ||
            nthreads > attributes.maxThreadsPerBlock) {
        if (failure) *failure=status::unsupported_launch_resources;
        return false;
    }
    if (cudaFuncSetAttribute(spanned,cudaFuncAttributeMaxDynamicSharedMemorySize,int(next.shared_bytes)) != cudaSuccess) {
        if (failure) *failure=status::unsupported_launch_resources;
        (void) cudaGetLastError(); return false;
    }
    int span_occupancy=0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&span_occupancy,spanned,nthreads,next.shared_bytes) != cudaSuccess || !span_occupancy) {
        if (failure) *failure=status::unsupported_launch_resources;
        (void) cudaGetLastError(); return false;
    }
    // Extra descriptor bytes may reduce streamed occupancy, but must not change stock Stream-K arithmetic.
    if (cudaFuncSetAttribute(ordinary,cudaFuncAttributeMaxDynamicSharedMemorySize,int(native_shared_bytes)) != cudaSuccess) {
        if (failure) *failure = status::unsupported_launch_resources;
        (void) cudaGetLastError(); return false;
    }
    int max_blocks_per_sm = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm,ordinary,nthreads,native_shared_bytes) != cudaSuccess) {
        if (failure) *failure = status::unsupported_launch_resources;
        (void) cudaGetLastError(); return false;
    }
    if (!max_blocks_per_sm) {
        if (failure) *failure = status::unsupported_launch_resources;
        return false;
    }
    const int max_blocks = max_blocks_per_sm*ggml_cuda_info().devices[ctx.device].nsm;
    next.native_blocks_limit=max_blocks;
    ggml_cuda_fattn_stream_k_plan stock_plan;
    if (!ggml_cuda_fattn_stream_k_plan_make(next.ntiles_dst,next.ntiles_kv,max_blocks,
            cc >= GGML_CUDA_CC_ADA_LOVELACE,false,stock_plan)) return false;
    const int blocks = stock_plan.blocks;
    next.blocks = {unsigned(blocks),1,1};
    if (span_count > (SIZE_MAX-127)/sizeof(ggml_cuda_kv_span)) return false;
    next.descriptor_bytes = (span_count*sizeof(ggml_cuda_kv_span)+127)/128*128;
    if (next.ntiles_dst%blocks != 0) {
        size_t entries = size_t(blocks);
        for (size_t factor : {size_t(ncols),size_t(2+DV/2)}) {
            if (entries > SIZE_MAX/factor) {
                if (failure) *failure = status::overflow;
                return false;
            }
            entries *= factor;
        }
        if (entries > (SIZE_MAX-next.descriptor_bytes)/sizeof(float2)) {
            if (failure) *failure = status::overflow;
            return false;
        }
        next.fixup_bytes = entries*sizeof(float2);
    }
    next.bytes = next.descriptor_bytes+next.fixup_bytes;
    if (resumable) {
        ggml_cuda_fattn_mma_resume_layout state;
        if (!ggml_cuda_fattn_mma_resume_layout_make(next.ntiles_dst,blocks,nthreads,ncols1,ncols2,state,next.ntiles_kv,true,DV) ||
                next.bytes > SIZE_MAX-127) {
            if (failure) *failure=status::overflow;
            return false;
        }
        next.block_map_offset=(next.bytes+127)/128*128;
        const size_t map_bytes=(size_t(blocks)*sizeof(uint32_t)+127)/128*128;
        if (map_bytes > SIZE_MAX-next.block_map_offset) return false;
        next.state_map_offset=next.block_map_offset+map_bytes;
        next.state_map_entries=state.map_entries;
        next.state_per_block=state.block_indexed;
        const size_t state_map_bytes=(state.map_entries*sizeof(uint32_t)+127)/128*128;
        if (state_map_bytes > SIZE_MAX-next.state_map_offset) return false;
        next.state_offset=next.state_map_offset+state_map_bytes;
        if (state.bytes > SIZE_MAX-next.state_offset) {
            if (failure) *failure=status::overflow;
            return false;
        }
        next.bytes=next.state_offset+state.bytes;
        if (state.bytes) {
            next.output_offset=next.bytes;
            const size_t payload=ggml_nbytes(dst);
            if (payload > SIZE_MAX-next.output_offset) {
                if (failure) *failure=status::overflow;
                return false;
            }
            next.bytes=next.output_offset+payload;
        }
        // Singleton slices write only fixup fragments until the last K tile, so no private output is needed.
    }
    cache.store(cache_key,{next,ordinary,spanned,native_shared_bytes});
    output = next;
    if (failure) *failure = status::success;
    return true;
}

static bool mma_span_launch_make(ggml_backend_cuda_context & ctx, const ggml_tensor * dst,
        size_t span_count, mma_span_launch & output, ggml_cuda_kv_stream_plan_status * failure = nullptr,
        bool resumable = false) {
    if (!dst || !dst->src[1] || !dst->src[2]) return false;
    const auto dk=dst->src[1]->ne[0], dv=dst->src[2]->ne[0];
    if (dk == 512 && dv == 512)
        return mma_span_launch_make_dimension<512,512>(ctx,dst,span_count,output,failure,resumable);
    if (dk == 256 && dv == 256)
        return mma_span_launch_make_dimension<256,256>(ctx,dst,span_count,output,failure,resumable);
    if (dk == 128 && dv == 128)
        return mma_span_launch_make_dimension<128,128>(ctx,dst,span_count,output,failure,resumable);
    if (failure) *failure=ggml_cuda_kv_stream_plan_status::unsupported_geometry;
    return false;
}
} // namespace

// Fixup blocks cannot exceed native residency; whole-tile launches need no fixup plane.
bool ggml_cuda_flash_attn_ext_mma_prefill_bound(ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,size_t & bytes,bool resumable) {
    mma_span_launch plan;
    if (!mma_span_launch_make(ctx,dst,resumable ? 3 : 1,plan,nullptr,resumable)) return false;
    size_t size=size_t(plan.native_blocks_limit);
    for (size_t factor : {size_t(plan.ncols1*plan.ncols2),size_t(2+dst->ne[0]/2),sizeof(float2)}) {
        if (size > SIZE_MAX/factor) return false;
        size*=factor;
    }
    if (size > SIZE_MAX-plan.descriptor_bytes) return false;
    size+=plan.descriptor_bytes;
    if (resumable) {
        const size_t blocks=std::max(size_t(plan.native_blocks_limit),size_t(plan.ntiles_dst));
        ggml_cuda_fattn_mma_resume_layout checkpoint;
        const int threads=ggml_cuda_fattn_mma_get_nthreads(dst->src[1]->ne[0],dst->ne[0],plan.ncols1*plan.ncols2,
            ggml_cuda_info().devices[ctx.device].cc);
        if (!ggml_cuda_fattn_mma_resume_layout_make(plan.ntiles_dst,blocks,threads,plan.ncols1,plan.ncols2,checkpoint,0,false,uint32_t(dst->ne[0]))) return false;
        for (size_t count : {blocks,checkpoint.slots}) {
            if (count > (SIZE_MAX-127)/sizeof(uint32_t) || size > SIZE_MAX-127) return false;
            size=(size+127)/128*128;
            const size_t add=(count*sizeof(uint32_t)+127)/128*128;
            if (add > SIZE_MAX-size) return false;
            size+=add;
        }
        const size_t payload=ggml_nbytes(dst);
        if (checkpoint.bytes > SIZE_MAX-size || payload > SIZE_MAX-size-checkpoint.bytes) return false;
        size+=checkpoint.bytes+payload;
    }
    bytes=size; return true;
}

size_t ggml_cuda_flash_attn_ext_mma_f16_spans_workspace(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst, size_t spans) {
    mma_span_launch plan;
    return mma_span_launch_make(ctx,dst,spans,plan) ? plan.bytes : 0;
}

// Report the same caller-owned layout and shared-memory usage used by the unchanged span launcher.
bool ggml_cuda_flash_attn_ext_mma_f16_spans_requirements(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst, size_t spans,
        ggml_cuda_kv_stream_workspace_requirements & output, ggml_cuda_kv_stream_plan_status * failure) {
    mma_span_launch plan;
    if (!mma_span_launch_make(ctx, dst, spans, plan, failure)) return false;
    output = {true, 0, plan.bytes, 128, plan.shared_bytes+plan.static_shared_bytes, true, true};
    return true;
}

struct mma_page_launch {
    const ggml_kv_stream_page_plan_view * view = nullptr;
    void * metadata = nullptr;
    ggml_cuda_kv_page_layout layout;
    uint32_t * launched = nullptr;
};

template<int DKQ, int DV, int ncols1, int ncols2, bool paged = false>
static bool ggml_cuda_flash_attn_ext_mma_f16_spans_case(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_cuda_kv_span * spans, size_t count,
        void * workspace, const mma_span_launch & plan,
        ggml_cuda_fattn_mma_resume_control control = {}, const mma_page_launch * pages = nullptr) {
    if (dst && dst->src[5] && !dst->src[3]) {
        ggml_tensor logical{}, mask{};
        if (!ggml_backend_execution_mask_metadata(dst,logical,mask)) return false;
        control.mask_bounds=static_cast<const int32_t *>(dst->src[5]->data);
        if (!control.mask_bounds) return false;
        return ggml_cuda_flash_attn_ext_mma_f16_spans_case<DKQ,DV,ncols1,ncols2,paged>(
            ctx,&logical,spans,count,workspace,plan,control,pages);
    }
    [[maybe_unused]] ggml_kv_mma_span_kernel_t kernel=nullptr;
    [[maybe_unused]] ggml_kv_mma_runtime_kernel_t runtime=nullptr;
    [[maybe_unused]] ggml_kv_mma_page_kernel_t page_kernel=nullptr;
    if constexpr (paged) {
        static_assert(DKQ == 256 && DV == 256 && ncols2 == 8 && (ncols1 == 4 || ncols1 == 8));
        if (!pages || !pages->view || !pages->metadata || !pages->launched) return false;
        const auto & device=ggml_cuda_info().devices[ctx.device];
        const int threads=ggml_cuda_fattn_mma_get_nthreads(DKQ,DV,ncols1*ncols2,device.cc);
        if (!ggml_cuda_kv_page_columns_supported(ggml_cuda_highest_compiled_arch(device.cc),ncols1)) return false;
        page_kernel=ggml_cuda_kv_stream_page_kernel(dst->src[1]->type,dst->src[2]->type,ncols1,plan.dense_strided);
        cudaFuncAttributes attributes{};
        if (!page_kernel || cudaFuncGetAttributes(&attributes,page_kernel) != cudaSuccess ||
                threads > attributes.maxThreadsPerBlock || attributes.sharedSizeBytes > device.smpbo ||
                plan.span_shared_offset > device.smpbo-attributes.sharedSizeBytes || plan.span_shared_offset > INT_MAX ||
                cudaFuncSetAttribute(page_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,
                int(plan.span_shared_offset)) != cudaSuccess) {
            (void) cudaGetLastError(); return false;
        }
        int occupancy=0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy,page_kernel,threads,plan.span_shared_offset) != cudaSuccess || !occupancy) {
            (void) cudaGetLastError(); return false;
        }
    } else if constexpr (DKQ == 512) {
        runtime=ggml_cuda_kv_stream_mma_runtime_kernel(dst->src[1]->type,dst->src[2]->type,
            ncols1,ncols2,plan.resumable,plan.dense_strided);
        if (!runtime) return false;
    } else {
        kernel=ggml_cuda_kv_stream_mma_kernel(dst->src[1]->type,dst->src[2]->type,ncols1,ncols2,
            plan.resumable,plan.dense_strided,uint32_t(DKQ),uint32_t(DV));
        if (!kernel) return false;
    }
    auto * device_spans = static_cast<ggml_cuda_kv_span *>(workspace);
    auto * meta = reinterpret_cast<float2 *>(static_cast<char *>(workspace)+plan.descriptor_bytes);
    auto * destination=plan.resumable && plan.output_offset ? reinterpret_cast<float *>(static_cast<char *>(workspace)+plan.output_offset) :
        static_cast<float *>(dst->data);

    auto * q = dst->src[0];
    auto * k = dst->src[1];
    auto * v = dst->src[2];
    auto * mask = dst->src[3];
    float scale;
    memcpy(&scale,dst->op_params,sizeof(scale));
    const uint3 ne01 = init_fastdiv_values(q->ne[1]);
    const int nthreads = ggml_cuda_fattn_mma_get_nthreads(DKQ,DV,ncols1*ncols2,ggml_cuda_info().devices[ctx.device].cc);
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const size_t shared_bytes=paged ? plan.span_shared_offset : plan.shared_bytes;
    const ggml_cuda_kernel_launch_params launch(
        plan.blocks,{unsigned(warp_size),unsigned(nthreads/warp_size),1},
        shared_bytes,ctx.stream());
    auto selected_launch=launch;
    std::vector<uint32_t> active_blocks;
    std::vector<uint32_t> state_ids;
    if (plan.resumable) {
        control.state_per_block=plan.state_per_block;
        const int tile=ggml_cuda_fattn_mma_get_nbatch_fa(DKQ,DV,ncols1*ncols2,ggml_cuda_info().devices[ctx.device].cc);
        try {
            active_blocks.reserve(plan.blocks.x);
            for (uint32_t b=0;b<plan.blocks.x;++b)
                if (ggml_cuda_fattn_mma_resume_block_active(plan.ntiles_dst,plan.ntiles_kv,plan.blocks.x,b,
                        control.first/tile,(control.end+tile-1)/tile)) active_blocks.push_back(b);
        } catch (const std::bad_alloc &) { return false; }
        if (active_blocks.empty()) return false;
        if (plan.state_map_entries) {
            auto * ids=reinterpret_cast<uint32_t *>(static_cast<char *>(workspace)+plan.state_map_offset);
            // Like the checkpoints, this immutable table belongs to the ordered operation, not each wave.
            // The first wave initializes it; later waves retain the same caller-owned scratch until fixup.
            if (!control.first) {
                try { state_ids.resize(plan.state_map_entries); }
                catch (const std::bad_alloc &) { return false; }
                if (!ggml_cuda_fattn_mma_resume_state_map(plan.ntiles_dst,plan.blocks.x,plan.ntiles_kv,
                        state_ids.data(),state_ids.size())) return false;
            }
            control.state_ids=ids;
        }
        control.native_blocks=plan.blocks.x;
        if (active_blocks.size() != plan.blocks.x) {
            auto * ids=reinterpret_cast<uint32_t *>(static_cast<char *>(workspace)+plan.block_map_offset);
            control.block_ids=ids;
            selected_launch=ggml_cuda_kernel_launch_params(
                {unsigned(active_blocks.size()),1,1},{unsigned(warp_size),unsigned(nthreads/warp_size),1},shared_bytes,ctx.stream());
        }
    }
    // All host allocation and rejection gates precede the first asynchronous write.
    if constexpr (paged) {
        CUDA_CHECK(cudaMemcpyAsync(static_cast<char *>(pages->metadata)+pages->layout.rows_offset,
            pages->view->rows,pages->view->row_count*sizeof(uint32_t),cudaMemcpyHostToDevice,ctx.stream()));
        CUDA_CHECK(cudaMemcpyAsync(static_cast<char *>(pages->metadata)+pages->layout.pages_offset,
            pages->view->device_pages,pages->view->count*sizeof(ggml_cuda_kv_page),cudaMemcpyHostToDevice,ctx.stream()));
    } else CUDA_CHECK(cudaMemcpyAsync(device_spans,spans,count*sizeof(*spans),cudaMemcpyHostToDevice,ctx.stream()));
    if (!state_ids.empty()) CUDA_CHECK(cudaMemcpyAsync(
        const_cast<uint32_t *>(control.state_ids),state_ids.data(),state_ids.size()*sizeof(uint32_t),cudaMemcpyHostToDevice,ctx.stream()));
    if (control.block_ids) CUDA_CHECK(cudaMemcpyAsync(
        const_cast<uint32_t *>(control.block_ids),active_blocks.data(),active_blocks.size()*sizeof(uint32_t),cudaMemcpyHostToDevice,ctx.stream()));
    const char * first_key = paged ? pages->view->device_pages[0].k : spans[0].k;
    const char * first_value = paged ? pages->view->device_pages[0].v : spans[0].v;
    const auto launch_kernel=[&](auto function,auto... extra) {
        ggml_cuda_kernel_launch(function,selected_launch,
            static_cast<const char *>(q->data),first_key,first_value,
            static_cast<const char *>(mask->data),(const char *)nullptr,(const int *)nullptr,
            destination,meta,
            scale,0.0f,1.0f,1.0f,uint32_t(1),0.0f,
            int32_t(q->ne[0]),ne01,int32_t(q->ne[2]),int32_t(q->ne[3]),
            int32_t(q->nb[1]),int32_t(q->nb[2]),int32_t(q->nb[3]),
            int32_t(k->ne[0]),int32_t(k->ne[1]),int32_t(k->ne[2]),int32_t(k->ne[3]),
            int32_t(k->nb[1]),int32_t(k->nb[2]),int64_t(k->nb[3]),
            int32_t(v->nb[1]),int32_t(v->nb[2]),int64_t(v->nb[3]),
            int32_t(mask->ne[1]),int32_t(mask->ne[2]),int32_t(mask->ne[3]),
            int32_t(mask->nb[1]),int32_t(mask->nb[2]),int64_t(mask->nb[3]),
            extra...);
    };
    if constexpr (paged) {
        launch_kernel(page_kernel,
            reinterpret_cast<const ggml_cuda_kv_page *>(static_cast<char *>(pages->metadata)+pages->layout.pages_offset),
            reinterpret_cast<const uint32_t *>(static_cast<char *>(pages->metadata)+pages->layout.rows_offset),
            mma_span_conversion_flags(dst),control);
        *pages->launched=uint32_t(active_blocks.size());
    } else if constexpr (DKQ == 512) launch_kernel(runtime,device_spans,int(count),int(plan.span_shared_offset),
        mma_span_conversion_flags(dst),control,k->type,v->type);
    else launch_kernel(kernel,device_spans,int(count),int(plan.span_shared_offset),mma_span_conversion_flags(dst),control);
    CUDA_CHECK(cudaGetLastError());

    if (plan.resumable && control.end < k->ne[1]) return true;

    const int blocks = int(plan.blocks.x);
    if (blocks%plan.ntiles_dst == 0 && blocks > plan.ntiles_dst) {
        const int bpt = blocks/plan.ntiles_dst;
        const uint3 fd0 = init_fastdiv_values(plan.ntiles_x*plan.ntiles_z_gqa*k->ne[2]);
        const uint3 fd1 = init_fastdiv_values(plan.ntiles_x*plan.ntiles_z_gqa);
        const uint3 fd2 = init_fastdiv_values(plan.ntiles_x);
        const ggml_cuda_kernel_launch_params fixup(
            {unsigned(plan.ntiles_dst),ncols1,ncols2},{DV,1,1},0,ctx.stream());
        ggml_cuda_kernel_launch(
            flash_attn_stream_k_fixup_uniform<DV,ncols1,ncols2>,fixup,
            destination,meta,
            q->ne[1],q->ne[2],k->ne[2],blocks,
            plan.gqa_ratio,bpt,fd0,fd1,fd2);
    } else if (plan.ntiles_dst%blocks != 0) {
        const int total_work = plan.ntiles_kv*plan.ntiles_dst;
        const uint3 fd0 = init_fastdiv_values(
            plan.ntiles_kv*plan.ntiles_x*plan.ntiles_z_gqa*k->ne[2]);
        const uint3 fd1 = init_fastdiv_values(
            plan.ntiles_kv*plan.ntiles_x*plan.ntiles_z_gqa);
        const uint3 fd2 = init_fastdiv_values(plan.ntiles_kv*plan.ntiles_x);
        const uint3 fd3 = init_fastdiv_values(plan.ntiles_kv);
        const ggml_cuda_kernel_launch_params fixup(
            {unsigned(blocks),ncols1,ncols2},{DV,1,1},0,ctx.stream());
        ggml_cuda_kernel_launch(
            flash_attn_stream_k_fixup_general<DV,ncols1,ncols2>,fixup,
            destination,meta,
            q->ne[1],q->ne[2],plan.gqa_ratio,total_work,fd0,fd1,fd2,fd3);
    }
    CUDA_CHECK(cudaGetLastError());
    if (plan.resumable && plan.output_offset) CUDA_CHECK(cudaMemcpyAsync(dst->data,destination,ggml_nbytes(dst),cudaMemcpyDeviceToDevice,ctx.stream()));
    return true;
}

static bool mma_span_launch_selected(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_cuda_kv_span * spans, size_t count, void * workspace, const mma_span_launch & plan,
        ggml_cuda_fattn_mma_resume_control control = {}) {
#define LAUNCH(C1,C2) if (plan.ncols1 == C1 && plan.ncols2 == C2) return \
    dst->ne[0] == 512 ? ggml_cuda_flash_attn_ext_mma_f16_spans_case<512,512,C1,C2>(ctx,dst,spans,count,workspace,plan,control) : \
    dst->ne[0] == 128 ? ggml_cuda_flash_attn_ext_mma_f16_spans_case<128,128,C1,C2>(ctx,dst,spans,count,workspace,plan,control) : \
    ggml_cuda_flash_attn_ext_mma_f16_spans_case<256,256,C1,C2>(ctx,dst,spans,count,workspace,plan,control);
    LAUNCH(1,8) LAUNCH(2,8) LAUNCH(4,8) LAUNCH(8,8) LAUNCH(4,2) LAUNCH(8,2)
#undef LAUNCH
    return false;
}

// Reserve raw native fragments and a private publication plane in the same caller-owned grant.
bool ggml_cuda_flash_attn_ext_mma_f16_resume_requirements(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst,
        ggml_cuda_kv_stream_workspace_requirements & output, ggml_cuda_kv_stream_plan_status * failure) {
    mma_span_launch plan;
    if (!mma_span_launch_make(ctx,dst,3,plan,failure,true)) return false;
    output={true,0,plan.bytes,128,plan.shared_bytes+plan.static_shared_bytes,true,true};
    return true;
}

// Quote the selected native topology and opaque configuration without allocating scratch.
bool ggml_cuda_flash_attn_ext_mma_f16_resume_plan(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst, ggml_kv_stream_resume_plan & output) {
    mma_span_launch plan;
    if (!mma_span_launch_make(ctx,dst,3,plan,nullptr,true)) return false;
    ggml_kv_stream_resume_plan next;
    next.heads=uint32_t(dst->src[0]->ne[2]); next.queries=uint32_t(dst->src[0]->ne[1]);
    next.splits=plan.blocks.x; next.tokens=size_t(dst->src[1]->ne[1]); next.bytes=plan.bytes;
    next.state_bytes=plan.output_offset ? plan.output_offset-plan.state_offset : 0;
    next.partial_offset=plan.output_offset; next.meta_offset=plan.descriptor_bytes;
    next.kernel_config[0]=2; next.kernel_config[1]=uint32_t(dst->src[1]->ne[2]);
    next.head_dim_k=uint32_t(dst->src[1]->ne[0]); next.head_dim_v=uint32_t(dst->src[2]->ne[0]);
    next.kernel_config[2]=uint32_t(ggml_cuda_fattn_mma_get_nbatch_fa(next.head_dim_k,next.head_dim_v,plan.ncols1*plan.ncols2,
        ggml_cuda_info().devices[ctx.device].cc));
    next.kernel_config[3]=uint32_t(plan.ncols1); next.kernel_config[4]=uint32_t(plan.ncols2);
    next.resume_resident=true;
    next.span_resume=true;
    output=next;
    return true;
}

// Consume one ordered complete-tile wave; only the final wave runs stock fixup and publishes output.
bool ggml_cuda_flash_attn_ext_mma_f16_resume(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_cuda_kv_span * spans, size_t count, void * workspace, size_t workspace_bytes,
        size_t first, size_t end, size_t active) {
    mma_span_launch plan;
    if (!spans || !count || count > 3 || !workspace || !mma_span_launch_make(ctx,dst,3,plan,nullptr,true) ||
            workspace_bytes < plan.bytes || uintptr_t(workspace)%128 ||
            plan.bytes > UINTPTR_MAX-uintptr_t(workspace)) return false;
    const auto * k=dst->src[1], * v=dst->src[2];
    const auto cc=ggml_cuda_info().devices[ctx.device].cc;
    const size_t tile=ggml_cuda_fattn_mma_get_nbatch_fa(k->ne[0],v->ne[0],plan.ncols1*plan.ncols2,cc);
    if (active < size_t(dst->src[0]->ne[1]) || !ggml_cuda_fattn_mma_resume_wave_validate(
            spans,count,active,size_t(k->ne[1]),tile,first,end,k->ne[2],
            ggml_row_size(k->type,k->ne[0]),ggml_row_size(v->type,v->ne[0]),
            ggml_is_quantized(k->type),ggml_is_quantized(v->type))) return false;
    const ggml_cuda_fattn_mma_resume_control control{static_cast<char *>(workspace)+plan.state_offset,int32_t(first),int32_t(end)};
    return mma_span_launch_selected(ctx,dst,spans,count,workspace,plan,control);
}

bool ggml_cuda_flash_attn_ext_mma_f16_pages(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * workspace, size_t workspace_bytes,
        const ggml_kv_stream_page_plan_view & view, void * metadata, size_t metadata_bytes, uint32_t & launched) {
    mma_span_launch plan;
    ggml_cuda_kv_page_layout layout;
    if (!dst || dst->ne[0] != 256 || !workspace || !metadata || uintptr_t(workspace)%128 || uintptr_t(metadata)%128 ||
            !mma_span_launch_make(ctx,dst,3,plan,nullptr,true) || workspace_bytes < plan.bytes ||
            plan.ncols2 != 8 || (plan.ncols1 != 4 && plan.ncols1 != 8) ||
            !view.count || !view.device_pages || !view.rows || !view.row_count ||
            view.native_tokens != size_t(dst->src[1]->ne[1]) || view.query_tokens != size_t(dst->src[0]->ne[1]) ||
            view.first > view.native_tokens || view.row_count > view.native_tokens-view.first ||
            !ggml_cuda_kv_page_layout_make(view.row_count,view.count,metadata_bytes,layout)) return false;
    const auto cc=ggml_cuda_info().devices[ctx.device].cc;
    const size_t tile=ggml_cuda_fattn_mma_get_nbatch_fa(256,256,plan.ncols1*plan.ncols2,cc);
    const size_t end=view.first+view.row_count;
    if (view.first%tile || (end != view.native_tokens && end%tile)) return false;
    const ggml_cuda_fattn_mma_resume_control control{
        static_cast<char *>(workspace)+plan.state_offset,int32_t(view.first),int32_t(end)};
    const mma_page_launch pages{&view,metadata,layout,&launched};
    if (plan.ncols1 == 4) return ggml_cuda_flash_attn_ext_mma_f16_spans_case<256,256,4,8,true>(
        ctx,dst,nullptr,0,workspace,plan,control,&pages);
    return ggml_cuda_flash_attn_ext_mma_f16_spans_case<256,256,8,8,true>(
        ctx,dst,nullptr,0,workspace,plan,control,&pages);
}

bool ggml_cuda_flash_attn_ext_mma_f16_spans(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_cuda_kv_span * spans, size_t count,
        void * workspace, size_t workspace_bytes) {
    mma_span_launch plan;
    if (!spans || !workspace || !mma_span_launch_make(ctx,dst,count,plan) ||
            workspace_bytes < plan.bytes || uintptr_t(workspace)%128) return false;
    const auto * k = dst->src[1], * v = dst->src[2];
    const int64_t active = int64_t(spans[count-1].first)+spans[count-1].tokens;
    if (active < dst->src[0]->ne[1] || active > k->ne[1] ||
            (active != k->ne[1] && (active+255)/256*256 != k->ne[1]) ||
            !ggml_cuda_kv_spans_validate(spans,count,active,k->ne[2],
            ggml_row_size(k->type,k->ne[0]),ggml_row_size(v->type,v->ne[0]),
            ggml_is_quantized(k->type),ggml_is_quantized(v->type))) return false;
    return mma_span_launch_selected(ctx,dst,spans,count,workspace,plan);
}

template<ggml_type type>
__global__ void flash_attn_ext_mma_convert_rows_kernel(
        const char * source, half * destination, int64_t source_stride, int64_t destination_stride, bool contiguous) {
    const int row = blockIdx.x;
    const int first = 8*threadIdx.x;
    auto * output = reinterpret_cast<half2 *>(reinterpret_cast<char *>(destination)+int64_t(row)*destination_stride);
    for (int i = 0; i < 8; i += 2)
        output[(first+i)/2] = ggml_cuda_fattn_decode_pair<type>(source+int64_t(row)*source_stride,first+i,contiguous);
}

bool ggml_cuda_flash_attn_ext_mma_prepare_rows(ggml_backend_cuda_context & ctx, ggml_type type);

// Load the existing row converter before a maximum-fit phase arena occupies the device.
bool ggml_cuda_flash_attn_ext_mma_prepare_rows(ggml_backend_cuda_context & ctx, ggml_type type) {
    ggml_cuda_set_device(ctx.device);
    cudaFuncAttributes attributes{};
    cudaError_t status;
    switch (type) {
#define PREPARE(TYPE) case GGML_TYPE_##TYPE: status = cudaFuncGetAttributes(&attributes,flash_attn_ext_mma_convert_rows_kernel<GGML_TYPE_##TYPE>); break;
        PREPARE(F32) PREPARE(F16) PREPARE(BF16) PREPARE(Q8_0)
        PREPARE(Q4_0) PREPARE(Q4_1) PREPARE(Q5_0) PREPARE(Q5_1)
#undef PREPARE
        default: return false;
    }
    if (status == cudaSuccess) return true;
    (void) cudaGetLastError();
    return false;
}

bool ggml_cuda_flash_attn_ext_mma_convert_rows(
        ggml_backend_cuda_context & ctx, ggml_type type,
        const char * source, half * destination, int rows, int64_t source_stride, int64_t destination_stride,
        bool contiguous, int width) {
    if (!source || !destination || (width != 128 && width != 256 && width != 512) || rows <= 0 || source_stride <= 0 ||
            destination_stride < width*int64_t(sizeof(half))) return false;
    const ggml_cuda_kernel_launch_params launch({unsigned(rows),1,1},{unsigned(width/8),1,1},0,ctx.stream());
    switch (type) {
#define CONVERT(TYPE) case GGML_TYPE_##TYPE: \
        ggml_cuda_kernel_launch(flash_attn_ext_mma_convert_rows_kernel<GGML_TYPE_##TYPE>,launch, \
            source,destination,source_stride,destination_stride,contiguous); break;
        CONVERT(F32) CONVERT(F16) CONVERT(BF16) CONVERT(Q8_0)
        CONVERT(Q4_0) CONVERT(Q4_1) CONVERT(Q5_0) CONVERT(Q5_1)
#undef CONVERT
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// Preserve the existing diagnostic entry point for head-256 callers.
bool ggml_cuda_flash_attn_ext_mma_convert_rows(
        ggml_backend_cuda_context & ctx, ggml_type type,
        const char * source, half * destination, int rows, int64_t source_stride, int64_t destination_stride,
        bool contiguous) {
    return ggml_cuda_flash_attn_ext_mma_convert_rows(ctx,type,source,destination,rows,source_stride,destination_stride,contiguous,256);
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    if (dst && dst->src[5] && !dst->src[3]) {
        ggml_tensor logical{}, mask{};
        if (!ggml_backend_execution_mask_metadata(dst,logical,mask)) return BEST_FATTN_KERNEL_NONE;
        logical.src[5] = nullptr;
        return ggml_cuda_get_best_fattn_kernel(device,&logical);
    }

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    if (ggml_flash_attn_ext_has_bias(dst) && !ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    const bool bias_indexed = ggml_flash_attn_ext_bias_is_indexed(dst);
    if (bias_indexed) {
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (Q->ne[0] != 128 && !(Q->ne[0] == 64 && logit_softcap == 0.0f)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (logit_softcap == 0.0f && Q->ne[1] == 1 && n_kv % FATTN_KQ_STRIDE == 0 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        // before Turing and on AMD the mma kernel does not read K/V through kv_rows
        if (kv_rows && !turing_mma_available(cc)) {
            return BEST_FATTN_KERNEL_TILE;
        }
        // tensor cores are only faster for sufficiently large matrices, from 64 columns, grouped Q heads count as columns
        if (volta_mma_available(cc) || turing_mma_available(cc)) {
            return Q->ne[1]*ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst) >= 64 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_TILE;
        }
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // the MMA kernel for DKQ=576 (MLA) reads V from the K data, a separate V needs the tile kernel,
    // which has only the ncols2 = 4 and 16 variants for DKQ=576 and does not read K/V through kv_rows
    if (K->ne[0] == 576 && !V_is_K_view) {
        return kv_rows || gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;
    }

    // without a bias only the MMA and vec kernels read K/V through kv_rows
    if (kv_rows) {
        if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
        // only for K/V pairs with a compiled vec kernel, the f16 fallback of the vec kernel also converts the whole cache
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    // On RDNA4 and RDNA3 the tile kernel is used for q4_0 and q8_0 K/V with GQA and few Q columns, its configs were tuned on RDNA4.
    if ((GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3(cc)) && ggml_cuda_flash_attn_ext_tile_shall_use_quant(cc, dst)) {
        return BEST_FATTN_KERNEL_TILE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    // the vec kernel cases with an indexed bias are selected above
    const bool can_use_vector_kernel = !bias_indexed && Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        if (can_use_vector_kernel) {
            const bool quantized = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);

            // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4, a quantized K/V needs a row converter
            const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                (!quantized || (ggml_get_to_fp16_rows_cuda(K->type) && ggml_get_to_fp16_rows_cuda(V->type))) &&
                ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
            if (!quantized) {
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else if (!sparse_decode) {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    // the tile kernel for DKQ=576 only has the ncols2 = 4 and 16 variants
    const best_fattn_kernel tile_kernel = Q->ne[0] == 576 && gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * ncols2 <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * ncols2 <= 16) {
            return tile_kernel; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

#ifdef GGML_USE_HIP
    // the sparse tile kernel needs ncols2 > 1, it also handles quantized K/V by converting them to f16
    // the conversion of all of K/V is slower than the vector kernel at small batch sizes unless the GQA ratio is large,
    // K/V are contiguous (fast conversion) and, on RDNA, the context is long
    const bool quantized_kv = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);
    const bool fast_convert = ggml_is_contiguously_allocated(K) && ggml_is_contiguously_allocated(V) &&
        (!GGML_CUDA_CC_IS_RDNA(cc) || n_kv >= 8192);
    if (tile_kernel != BEST_FATTN_KERNEL_NONE &&
            gqa_opt_applies && gqa_ratio % 2 == 0 && (!quantized_kv || Q->ne[1] > 2 || (gqa_ratio >= 12 && fast_convert)) &&
            ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, Q->ne[0], V->ne[0])) {
        return BEST_FATTN_KERNEL_TILE;
    }
#endif // GGML_USE_HIP

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * ncols2 > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * ncols2 > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * ncols2 > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * ncols2 > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * ncols2 > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Mask-less attention with many queries (e.g. vision encoders) cannot use the GQA tiles above.
    // The WMMA kernel is still much faster than the tile kernel for this case:
    if (amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return tile_kernel;
}

ggml_cuda_kv_stream_kernel_family ggml_cuda_flash_attn_ext_kernel_family(int device, const ggml_tensor * dst) {
    using family = ggml_cuda_kv_stream_kernel_family;
    switch (ggml_cuda_get_best_fattn_kernel(device, dst)) {
        case BEST_FATTN_KERNEL_VEC: return family::vector;
        case BEST_FATTN_KERNEL_TILE: return family::tile;
        case BEST_FATTN_KERNEL_MMA_F16: return family::mma;
        case BEST_FATTN_KERNEL_NONE: return family::none;
    }
    return family::none;
}

static size_t ggml_cuda_flash_attn_ext_selected_alloc_size_for_device(
        int device, ggml_cuda_kv_stream_kernel_family kernel, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case ggml_cuda_kv_stream_kernel_family::tile:
            need_f16_K = !ggml_cuda_flash_attn_ext_tile_can_use_quant(ggml_cuda_info().devices[device].cc, dst);
            need_f16_V = need_f16_K;
            break;
        case ggml_cuda_kv_stream_kernel_family::mma:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case ggml_cuda_kv_stream_kernel_family::vector: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case ggml_cuda_kv_stream_kernel_family::none:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

size_t ggml_cuda_flash_attn_ext_selected_alloc_size(ggml_cuda_kv_stream_kernel_family kernel, const ggml_tensor * dst) {
    return ggml_cuda_flash_attn_ext_selected_alloc_size_for_device(ggml_cuda_get_device(), kernel, dst);
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    return ggml_cuda_flash_attn_ext_selected_alloc_size_for_device(
        device, ggml_cuda_flash_attn_ext_kernel_family(device, dst), dst);
}

void ggml_cuda_flash_attn_ext_selected(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_kv_stream_kernel_family family) {
    ggml_cuda_set_device(ctx.device);
    switch (family) {
        case ggml_cuda_kv_stream_kernel_family::none:
            GGML_ABORT("fatal error");
        case ggml_cuda_kv_stream_kernel_family::tile:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case ggml_cuda_kv_stream_kernel_family::vector:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case ggml_cuda_kv_stream_kernel_family::mma:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    ggml_cuda_flash_attn_ext_selected(ctx, dst, ggml_cuda_flash_attn_ext_kernel_family(ctx.device, dst));
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}
