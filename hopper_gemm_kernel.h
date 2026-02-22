/******************************************************************************
 * Copyright (c) 2024 Colfax Research                                         *
 ******************************************************************************/
#pragma once

#include "cute/tensor.hpp"

#include <cutlass/arch/barrier.h>
#include <cutlass/cutlass.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include <cutlass/numeric_conversion.h>
#include "cutlass/pipeline/pipeline.hpp"

#include "kernel_traits.h"
#include "tile_scheduler.hpp"
#include "mainloop_sm90_tma_gmma_ws.hpp"
#include "epilogue_sm90_tma_ws.hpp"

#include <nvshmem.h>
#include <nvshmemx.h>

namespace cfx {

using namespace cute;

// We will use 2 SM to launch this kernel.
template<class TC>
__global__ void 
__launch_bounds__(20 * cutlass::NumThreadsPerWarp, 1)
nvshmem_put_kernel_full(TC* dst, TC* src, int num_elements, int peer_pe) {
    int num_elements_per_block = cutlass::ceil_div(num_elements, gridDim.x);
    int blockoffset = blockIdx.x * num_elements_per_block;

        if constexpr (std::is_same_v<TC, cutlass::half_t>) {
            nvshmemx_half_put_block(reinterpret_cast<half*>(dst) + blockoffset, 
                             reinterpret_cast<half*>(src) + blockoffset, 
                             min(num_elements_per_block, num_elements - blockoffset), peer_pe);
        } else {
            nvshmemx_putmem_block(reinterpret_cast<half*>(dst) + blockoffset, 
                             reinterpret_cast<half*>(src) + blockoffset, 
                             min(num_elements_per_block*sizeof(TC), (num_elements - blockoffset)*sizeof(TC)), peer_pe);
        }

}

// We will use 2 SM to launch this kernel.
template<class TC, typename TileScheduler>
__global__ void 
__launch_bounds__(20 * cutlass::NumThreadsPerWarp, 1)
nvshmem_put_kernel(TC* dst, TC* src, int* signal, int wave_num, int num_sm, typename TileScheduler::Params const scheduler_params, int num_elements, int peer_pe, long long* comm_T) {
    int num_elements_per_block = cutlass::ceil_div(num_elements, gridDim.x);
    int blockoffset = blockIdx.x * num_elements_per_block;
    volatile int* v_signal = (volatile int*)signal;

    for (int i = 0; i < wave_num; i++) {
        if (threadIdx.x == 0) {
            int expected_count = (i < wave_num - 1) ? num_sm : (scheduler_params.mn_blocks % num_sm == 0 ? num_sm : scheduler_params.mn_blocks % num_sm);
            while (v_signal[i] < expected_count) {
                // rotate and wait;
            }
        }

        unsigned long long start, end;
        if (threadIdx.x == 0) {
            asm volatile("mov.u64 %0, %globaltimer;" : "=l"(start));
        }

        __syncthreads();

        if constexpr (std::is_same_v<TC, cutlass::half_t>) {
            nvshmemx_half_put_block(reinterpret_cast<half*>(dst) + i*num_elements + blockoffset, 
                             reinterpret_cast<half*>(src) + i*num_elements + blockoffset, 
                             min(num_elements_per_block, num_elements - blockoffset), peer_pe);
        } else {
            nvshmemx_putmem_block(reinterpret_cast<half*>(dst) + i*num_elements + blockoffset, 
                             reinterpret_cast<half*>(src) + i*num_elements + blockoffset, 
                             min(num_elements_per_block*sizeof(TC), (num_elements - blockoffset)*sizeof(TC)), peer_pe);
        }

        if (threadIdx.x == 0) {
            asm volatile("mov.u64 %0, %globaltimer;" : "=l"(end));
            comm_T[i+blockIdx.x * wave_num] = (end - start); 
        }

    }

}

template <typename Ktraits, typename TileScheduler>
__global__ void
__launch_bounds__(Ktraits::kNWarps * cutlass::NumThreadsPerWarp, 1)
    hopper_gemm_ws(CUTE_GRID_CONSTANT typename CollectiveMainloop<Ktraits>::Params const mainloop_params,
                    CUTE_GRID_CONSTANT typename CollectiveEpilogue<Ktraits>::Params const epilogue_params,
                    CUTE_GRID_CONSTANT typename TileScheduler::Params const scheduler_params
                    ) {

    // using TileShape_MNK = Shape<Int<kBlockM>, Int<kBlockN>, Int<kBlockK>>;
    // 这里具体含义是C矩阵上划分的tile尺寸
    using TileShape_MNK = typename Ktraits::TileShape_MNK;
    using ClusterShape = typename Ktraits::ClusterShape_MNK;

    static constexpr int NumMmaThreads = size(typename Ktraits::TiledMma{});
    // 1个warp_group做数据搬运
    static constexpr int NumCopyThreads = cutlass::NumThreadsPerWarpGroup;

    using CollectiveMainloop = CollectiveMainloop<Ktraits>;
    using CollectiveEpilogue = CollectiveEpilogue<Ktraits>;

    using MainloopPipeline = typename Ktraits::MainloopPipeline;
    using PipelineParams = typename MainloopPipeline::Params;
    using PipelineState = typename MainloopPipeline::PipelineState;

    extern __shared__ char shared_memory[];
    auto &shared_storage = *reinterpret_cast<typename Ktraits::SharedStorage*>(shared_memory);

    int const lane_predicate = cute::elect_one_sync();
    int const warp_idx = cutlass::canonical_warp_idx_sync();

    // Issue Tma Descriptor Prefetch from a single thread
    if (warp_idx == 0 && lane_predicate) {
        CollectiveMainloop::prefetch_tma_descriptors(mainloop_params);
        CollectiveEpilogue::prefetch_tma_descriptors(epilogue_params);
    }

    // Obtain warp index
    // 当前thread在整个WarpGroup内的位置
    int const warp_group_thread_idx = threadIdx.x % cutlass::NumThreadsPerWarpGroup;

    PipelineParams pipeline_params;
    pipeline_params.transaction_bytes = CollectiveMainloop::TmaTransactionBytes;
    int warp_group_idx = cutlass::canonical_warp_group_idx();
    pipeline_params.role = warp_group_idx == 0
        ? MainloopPipeline::ThreadCategory::Producer
        : MainloopPipeline::ThreadCategory::Consumer;
    pipeline_params.is_leader = warp_group_thread_idx == 0;
    pipeline_params.num_consumers = NumMmaThreads;

    if (warp_idx == 0 && lane_predicate) {
        shared_storage.barrier_C.init(size(ClusterShape{}) /*numThreads*/);
    }
    // We're counting on pipeline to call cutlass::arch::fence_barrier_init();
    MainloopPipeline pipeline(shared_storage.pipeline, pipeline_params, ClusterShape{});

    CollectiveMainloop collective_mainloop;
    CollectiveEpilogue collective_epilogue;

    // We need this to guarantee that the Pipeline init is visible to all producers and consumer blocks in the Cluster
    if constexpr (size(ClusterShape{}) > 1) {
        cute::cluster_arrive_relaxed();
        cute::cluster_wait();
    } else {
        __syncthreads();
    }

    static_assert(Ktraits::kNWarps == 8 || Ktraits::kNWarps == 12 || Ktraits::kNWarps == 16 || Ktraits::kNWarps == 20);
    if (warp_group_idx == 0) {  // Producer
        // cutlass::arch::warpgroup_reg_dealloc<24>();
        cutlass::arch::warpgroup_reg_dealloc<Ktraits::kNWarps - 4 == 16 ? 32 : 24>();

        int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
        if (warp_idx_in_warpgroup == 0) {  // Load A, B in producer warp 0
            PipelineState smem_pipe_write = cutlass::make_producer_start_state<MainloopPipeline>();

            int work_idx = 0;

            TileScheduler scheduler(scheduler_params);

            for (auto work_tile_info = scheduler.get_initial_work();
                 work_tile_info.is_valid(scheduler_params);
                 work_tile_info = scheduler.get_next_work(work_tile_info)) {
                auto block_coord = work_tile_info.get_block_coord(scheduler_params);

                collective_mainloop.load(mainloop_params, pipeline, smem_pipe_write,
                                         shared_storage, scheduler,
                                         work_tile_info, block_coord, work_idx);
                ++work_idx;
            }
            collective_mainloop.load_tail(pipeline, smem_pipe_write);
        }
        // if (threadIdx.x == 0)
        //   print("%d PRODUCER done\n", blockIdx.x);
    } else {  // Consumer
        // cutlass::arch::warpgroup_reg_alloc<Ktraits::kNWarps == 12 ? 240 : 160>();
        cutlass::arch::warpgroup_reg_alloc<Ktraits::kNWarps == 8 ? 256 :
            Ktraits::kNWarps == 12 ? 240 : Ktraits::kNWarps == 16 ? 160 : 112>();

        TileScheduler scheduler(scheduler_params);
        
        // Initialize matmul objects.
        typename Ktraits::TiledMma tiled_mma;

        PipelineState smem_pipe_read;
        // PipelineState smem_pipe_release;

        collective_mainloop.mma_init();
        // scheduler.init_consumer();

        int work_idx = 0;
        CUTLASS_PRAGMA_NO_UNROLL
        for (auto work_tile_info = scheduler.get_initial_work();
             work_tile_info.is_valid(scheduler_params);
             work_tile_info = scheduler.get_next_work(work_tile_info)) {
            // GEMM accumulator.
            Tensor tCrC = partition_fragment_C(tiled_mma, select<0, 1>(TileShape_MNK{})); // (M, N)
            clear(tCrC);

            unsigned long long start;
            asm volatile("mov.u64 %0, %globaltimer;" : "=l"(start));

            auto block_coord = work_tile_info.get_block_coord(scheduler_params);
            auto thread_idx = threadIdx.x - NumCopyThreads;


            collective_mainloop.mma(mainloop_params, pipeline, smem_pipe_read,
                                    tCrC, thread_idx, work_idx,
                                    shared_storage, scheduler, block_coord);

            scheduler.fixup(work_tile_info, tCrC, warp_group_idx - 1, thread_idx);
            // if (threadIdx.x == 128)
            //   print("%d finished MMA on (%d, %d, %d, %d)\n", blockIdx.x, get<0>(block_coord), get<1>(block_coord), get<2>(block_coord), get<3>(block_coord));

            // always return true while DataParrallel schedule.
            if (work_tile_info.compute_epilogue(scheduler_params)) {
            // if (threadIdx.x == 128)
            //   print("%d compute epilogue on (%d, %d, %d, %d)\n", blockIdx.x, get<0>(block_coord), get<1>(block_coord), get<2>(block_coord), get<3>(block_coord));
            collective_epilogue.store(epilogue_params, scheduler_params.mn_blocks, tCrC, shared_storage, tiled_mma,
                                      thread_idx, block_coord, start);
            }
            collective_epilogue.post_store();
            // if (threadIdx.x == 128)
            //   print("%d done consuming (%d, %d, %d, %d)\n", blockIdx.x, get<0>(block_coord), get<1>(block_coord), get<2>(block_coord), get<3>(block_coord));

            ++work_idx;
        }
        collective_epilogue.store_tail();
    } 

}

} // namespace cfx
