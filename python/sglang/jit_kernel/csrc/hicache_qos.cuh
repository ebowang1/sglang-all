// Reuse the native HiCache register loads/stores (and their JIT source hash).
#include "hicache.cuh"

#include <cuda/atomic>

namespace hicache_qos {

// Match native HiCache's CTA width and quota: one controller and 31 copy
// warps per CTA. Both HiCache streams together can park at most four CTAs.
constexpr int kQuota = 2;
constexpr int kThreads = 1024;
constexpr int kCopyWarps = kThreads / 32 - 1;
constexpr int kTile = 4096;  // bytes per item between shared-memory checkpoints
constexpr uint64_t kPauseTimeoutNs = 5'000'000'000ULL;
using SharedWord = cuda::atomic_ref<uint32_t, cuda::thread_scope_block>;

SGL_DEVICE uint64_t now_ns() {
  uint64_t value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
  return value;
}

// The two mapped words are naturally aligned. Only this GPU accesses them
// during a transfer. Use system-scope loads/stores, not read-only cached loads.
SGL_DEVICE uint32_t read_signal(const uint32_t* ptr) {
  uint32_t value;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(ptr) : "memory");
  return value;
}

SGL_DEVICE void publish(uint32_t* ptr, uint32_t value) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(value) : "memory");
}

__global__ void mark(uint32_t* ptr, uint32_t value) {
  publish(ptr, value);
}

// Bounded stream-ordered device clock. No per-token D2H or synchronization.
__global__ void probe_tick_kernel(unsigned long long* rows, int64_t tag) {
  unsigned long long ns;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
  auto i = atomicAdd(rows, 1ULL);
  if (i < 524288) {
    rows[2*i+2] = ns;
    rows[2*i+3] = tag;
  }
}

inline void probe_tick(tvm::ffi::TensorView anchor, int64_t address, int64_t tag) {
  host::LaunchKernel(1, 1, anchor.device())(
      probe_tick_kernel, reinterpret_cast<unsigned long long*>(address), tag);
}

// Single ordered Decode stream, lifetime-stable addresses during graph replay.
__global__ void mark_pd(uint64_t* counter, uint64_t* host, bool pause) {
  const uint64_t word = (++*counter << 1) | uint64_t(pause);
  asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(host), "l"(word) : "memory");
}

inline void write_pd(tvm::ffi::TensorView anchor, int64_t counter, int64_t address, bool pause) {
  host::RuntimeCheck(anchor.device().device_type == kDLCUDA && counter && address &&
                     !(counter % 8) && !(address % 8), "Invalid PD marker");
  host::LaunchKernel(1, 1, anchor.device())(
      mark_pd, reinterpret_cast<uint64_t*>(counter), reinterpret_cast<uint64_t*>(address), pause);
}

inline int64_t mapped_host_address(tvm::ffi::TensorView anchor, int64_t address) {
  host::RuntimeCheck(anchor.device().device_type == kDLCUDA && address != 0, "Expected CUDA anchor and host address");
  cudaPointerAttributes attr{};
  host::RuntimeDeviceCheck(cudaPointerGetAttributes(&attr, reinterpret_cast<void*>(address)));
  host::RuntimeCheck(attr.type == cudaMemoryTypeHost && attr.devicePointer, "HiCache requires mapped pinned host memory");
  return reinterpret_cast<int64_t>(attr.devicePointer);
}

inline int64_t register_read_group(tvm::ffi::TensorView anchor, int64_t address, int64_t size) {
  host::RuntimeCheck(anchor.device().device_type == kDLCUDA && address != 0 && size > 0, "Invalid READ group");
  host::RuntimeDeviceCheck(cudaHostRegister(reinterpret_cast<void*>(address), size, cudaHostRegisterMapped));
  return mapped_host_address(anchor, address);
}

inline void write_read_group(tvm::ffi::TensorView anchor, int64_t address, int64_t epoch) {
  host::LaunchKernel(1, 1, anchor.device())(mark, reinterpret_cast<uint32_t*>(address), uint32_t(epoch));
}

inline void write(tvm::ffi::TensorView anchor, int64_t address, bool paused) {
  host::LaunchKernel(1, 1, anchor.device())(mark, reinterpret_cast<uint32_t*>(address), uint32_t(paused));
}

SGL_DEVICE uint32_t copy_pause(uint32_t* signal, const uint32_t* demand, uint32_t layer) {
  const uint32_t pause = read_signal(signal);
  return pause && (!demand || read_signal(demand) < layer);
}

SGL_DEVICE void control(uint32_t* signal, SharedWord gate, SharedWord done,
                        const uint32_t* demand, uint32_t layer) {
  uint64_t since = 0;
  while (done.load(cuda::memory_order_relaxed) != kCopyWarps) {
    const uint32_t pause = copy_pause(signal, demand, layer);
    if (pause) {
      const uint64_t now = now_ns();
      if (!since) since = now;
      if (now - since >= kPauseTimeoutNs) {
        publish(signal + 1, 1);  // sticky diagnostic; do NOT change the rank-wide signal
        gate.store(0, cuda::memory_order_relaxed);
        return;  // fail open for this CTA's remaining work
      }
    } else {
      since = 0;
    }
    gate.store(pause, cuda::memory_order_relaxed);
    __nanosleep(1000);
  }
}

SGL_DEVICE void checkpoint(SharedWord gate) {
  if (threadIdx.x % 32 == 0) {
    while (gate.load(cuda::memory_order_relaxed)) __nanosleep(128);
  }
  __syncwarp();  // always called by a *whole* warp, including inactive tail subgroups
}

SGL_DEVICE void copy_warp8(const char* src, char* dst, int bytes) {
  for (int i = (threadIdx.x % 32) * 8; i < bytes; i += 32 * 8) {
    uint64_t v;
    asm volatile("ld.global.nc.b64 %0,[%1];" : "=l"(v) : "l"(src + i) : "memory");
    asm volatile("st.global.cg.b64 [%0],%1;" :: "l"(dst + i), "l"(v) : "memory");
  }
}

template <int kBytes, int kLanes>
SGL_DEVICE void copy_vec(const char* src, char* dst) {
  const auto v = device::load_vec<kBytes, kLanes>(src);
  device::store_vec<kBytes, kLanes>(dst, v);
}

struct CopyParams {
  uint32_t* signal;
  uintptr_t src, dst;
  const void *src_indices, *dst_indices;
  int64_t count, layers, bytes, src_stride, dst_stride, src_max, dst_max;
  bool src_i32, dst_i32;
  const uint32_t* demand;
  uint32_t layer;
};

SGL_DEVICE int64_t index_at(const void* ptr, bool i32, int64_t i) {
  return i32 ? static_cast<const int32_t*>(ptr)[i] : static_cast<const int64_t*>(ptr)[i];
}

template <int kBytes, int kUnroll, bool kTable>
__global__ __launch_bounds__(kThreads) void transfer(CopyParams p) {
  constexpr int kLanes = 32 / kUnroll;
  constexpr int kAlignment = kBytes ? 128 / kLanes : 8;
  __shared__ uint32_t paused, finished;
  if (!threadIdx.x) {
    paused = copy_pause(p.signal, p.demand, p.layer);
    finished = 0;
  }
  __syncthreads();
  SharedWord gate(paused), done(finished);
  const int warp = threadIdx.x / 32;
  if (!warp) {
    if (!threadIdx.x) control(p.signal, gate, done, p.demand, p.layer);
    return;
  }

  // 'base' is warp-uniform. A subgroup without a row in the last iteration
  // skips the data operations, but never a checkpoint or completion barrier.
  const int64_t first = (blockIdx.x * kCopyWarps + warp - 1) * kUnroll;
  const int64_t step = gridDim.x * kCopyWarps * kUnroll;
  for (int64_t base = first; base < p.count; base += step) {
    const int64_t i = base + threadIdx.x % 32 / kLanes;
    const bool active = i < p.count;
    const int64_t s = active ? index_at(p.src_indices, p.src_i32, i) : 0;
    const int64_t d = active ? index_at(p.dst_indices, p.dst_i32, i) : 0;
    if (active && (s < 0 || s > p.src_max || d < 0 || d > p.dst_max)) __trap();
    const int64_t layers = kTable ? p.layers : 1;
    const int64_t bytes = kBytes ? kBytes : p.bytes;
    for (int64_t layer = 0; layer < layers; ++layer) {
      uintptr_t src = p.src, dst = p.dst;
      if constexpr (kTable) {
        src = reinterpret_cast<const uintptr_t*>(src)[layer];
        dst = reinterpret_cast<const uintptr_t*>(dst)[layer];
        if (!src || !dst || (src | dst) % kAlignment) __trap();
      }
      const auto from = reinterpret_cast<const char*>(src) + s * p.src_stride;
      const auto to = reinterpret_cast<char*>(dst) + d * p.dst_stride;
      for (int64_t off = 0; off < bytes; off += kTile) {
        checkpoint(gate);
        if (!active) continue;
        if constexpr (!kBytes) {
          const int n = p.bytes - off < kTile ? static_cast<int>(p.bytes - off) : kTile;
          copy_warp8(from + off, to + off, n);
        } else if constexpr (kBytes <= kTile) {
          copy_vec<kBytes, kLanes>(from, to);
        } else {
          if constexpr (kBytes % kTile != 0) {
            if (off == kBytes - kBytes % kTile) {
              copy_vec<kBytes % kTile, kLanes>(from + off, to + off);
              continue;
            }
          }
          copy_vec<kTile, kLanes>(from + off, to + off);
        }
      }
    }
  }
  __syncwarp();
  if (threadIdx.x % 32 == 0) done.fetch_add(1, cuda::memory_order_relaxed);  // also for idle warps
}

template <int kBytes, int kUnroll, bool kTable>
void copy(
    tvm::ffi::TensorView src_indices,
    tvm::ffi::TensorView dst_indices,
    int64_t signal,
    int64_t src,
    int64_t dst,
    int64_t layers,
    int64_t bytes,
    int64_t src_stride,
    int64_t dst_stride,
    int64_t src_max,
    int64_t dst_max,
    int64_t demand,
    int64_t layer) {
  const int64_t count = src_indices.size(0);
  if (!count || !layers) return;
  const CopyParams p{
      reinterpret_cast<uint32_t*>(signal), static_cast<uintptr_t>(src), static_cast<uintptr_t>(dst),
      src_indices.data_ptr(), dst_indices.data_ptr(), count, layers, bytes, src_stride, dst_stride, src_max, dst_max,
      src_indices.dtype().bits == 32, dst_indices.dtype().bits == 32,
      reinterpret_cast<const uint32_t*>(demand), static_cast<uint32_t>(layer)};
  const int blocks = std::min<int64_t>(kQuota, 1 + (count - 1) / (kCopyWarps * kUnroll));
  host::LaunchKernel(blocks, kThreads, src_indices.device())(transfer<kBytes, kUnroll, kTable>, p);
}

}  // namespace hicache_qos
