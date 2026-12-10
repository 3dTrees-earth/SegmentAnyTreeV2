// SATv2-opt: farthest point sampling with torch_cluster 1.6.3's picks on all SMs.
// Ported unchanged from 3dtrees_forestmamba (oneformer3d/csrc/fm_kernels.cu @ 53ddbde, ForestMamba 1.0.3).
//
// fm_fps: farthest point sampling. torch_cluster launches one 256-thread block
// per cloud, so a single cloud runs on one SM. This version keeps its per-point
// arithmetic (same loop, so nvcc contracts it the same way), its 5e4 initial
// distance and its tie rule (highest distance; on a tie the lowest n % 256, then
// the lowest n), and spreads each step over the whole GPU with one 64-bit
// atomicMax per block. The caller draws the start index exactly like
// torch_cluster (see oneformer3d/fm_kernels.py).
//

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {

__device__ __forceinline__ unsigned long long pack(float v, long long n) {
  unsigned int key = ((unsigned int)(n & 255) << 23) | (unsigned int)(n >> 8);
  return ((unsigned long long)__float_as_uint(v) << 32) |
         (unsigned long long)(0xFFFFFFFFu - key);
}

__device__ __forceinline__ long long unpack(unsigned long long p) {
  unsigned int key = 0xFFFFFFFFu - (unsigned int)(p & 0xFFFFFFFFull);
  long long hi = key >> 23, lo = key & ((1u << 23) - 1);
  return lo * 256 + hi;
}

__global__ void fps_step(const float* __restrict__ src, float* __restrict__ dist,
                         const unsigned long long* __restrict__ prev,
                         unsigned long long* __restrict__ cur, const long long start,
                         const int first, const long long N, const long long dim) {
  long long old = first ? start : unpack(*prev);
  unsigned long long best = 0ull;
  bool have = false;
  for (long long n = blockIdx.x * (long long)blockDim.x + threadIdx.x; n < N;
       n += (long long)gridDim.x * blockDim.x) {
    float tmp, dd = 0.f;
    for (long long d = 0; d < dim; d++) {
      tmp = src[dim * old + d] - src[dim * n + d];
      dd += tmp * tmp;
    }
    dd = min(dist[n], dd);
    dist[n] = dd;
    unsigned long long p = pack(dd, n);
    if (!have || p > best) { best = p; have = true; }
  }
  for (int off = 16; off > 0; off >>= 1) {
    unsigned long long o = __shfl_down_sync(0xffffffff, best, off);
    if (o > best) best = o;
  }
  __shared__ unsigned long long warp_best[32];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) warp_best[wid] = best;
  __syncthreads();
  if (wid == 0) {
    best = (lane < (blockDim.x + 31) / 32) ? warp_best[lane] : 0ull;
    for (int off = 16; off > 0; off >>= 1) {
      unsigned long long o = __shfl_down_sync(0xffffffff, best, off);
      if (o > best) best = o;
    }
    if (lane == 0 && best) atomicMax(cur, best);
  }
}

__global__ void fps_decode(const unsigned long long* slots, int64_t* out, long long k,
                           long long start) {
  long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i == 0) out[0] = start;
  if (i > 0 && i < k) out[i] = unpack(slots[i - 1]);
}


// SATv2-opt: the same FPS step for a batch of clouds (one launch per step for all clouds). Cloud b owns rows
// offsets[b]..offsets[b+1] of src and dist; blockIdx.y selects the cloud. Per-cloud arithmetic and tie rule
// are those of fps_step, so each cloud gets the picks it gets alone (given the same start).
__global__ void fps_step_batched(const float* __restrict__ src, float* __restrict__ dist,
                                 const int64_t* __restrict__ offsets, const int64_t* __restrict__ starts,
                                 const int64_t* __restrict__ ks, unsigned long long* __restrict__ slots,
                                 const long long m, const long long kmax, const long long dim) {
  const long long b = blockIdx.y;
  if (m >= ks[b]) return;
  const long long base = offsets[b], N = offsets[b + 1] - offsets[b];
  long long old = (m == 1) ? starts[b] : unpack(slots[b * kmax + m - 2]);
  unsigned long long best = 0ull;
  bool have = false;
  for (long long n = blockIdx.x * (long long)blockDim.x + threadIdx.x; n < N;
       n += (long long)gridDim.x * blockDim.x) {
    float tmp, dd = 0.f;
    for (long long d = 0; d < dim; d++) {
      tmp = src[dim * (base + old) + d] - src[dim * (base + n) + d];
      dd += tmp * tmp;
    }
    dd = min(dist[base + n], dd);
    dist[base + n] = dd;
    unsigned long long p = pack(dd, n);
    if (!have || p > best) { best = p; have = true; }
  }
  for (int off = 16; off > 0; off >>= 1) {
    unsigned long long o = __shfl_down_sync(0xffffffff, best, off);
    if (o > best) best = o;
  }
  __shared__ unsigned long long warp_best[32];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) warp_best[wid] = best;
  __syncthreads();
  if (wid == 0) {
    best = (lane < (blockDim.x + 31) / 32) ? warp_best[lane] : 0ull;
    for (int off = 16; off > 0; off >>= 1) {
      unsigned long long o = __shfl_down_sync(0xffffffff, best, off);
      if (o > best) best = o;
    }
    if (lane == 0 && best) atomicMax(slots + b * kmax + m - 1, best);
  }
}

__global__ void fps_decode_batched(const unsigned long long* slots, const int64_t* starts, const int64_t* ks,
                                   int64_t* out, const long long B, const long long kmax) {
  long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i >= B * kmax) return;
  long long b = i / kmax, j = i % kmax;
  if (j >= ks[b]) { out[i] = -1; return; }
  out[i] = (j == 0) ? starts[b] : unpack(slots[b * kmax + j - 1]);
}
}  // namespace

torch::Tensor fm_fps(torch::Tensor src, int64_t start, int64_t k) {
  TORCH_CHECK(src.is_cuda() && src.scalar_type() == torch::kFloat && src.dim() == 2,
              "fm_fps expects a CUDA float32 (N, D) tensor");
  TORCH_CHECK(k >= 1 && start >= 0 && start < src.size(0), "fm_fps: bad k or start");
  TORCH_CHECK(src.size(0) < (1LL << 31), "fm_fps: at most 2^31 - 1 points");
  const c10::cuda::CUDAGuard guard(src.device());
  src = src.contiguous();
  const long long N = src.size(0), dim = src.size(1);
  auto dist = torch::full({N}, 5e4, src.options());
  auto slots = torch::zeros({std::max<int64_t>(k - 1, 1)}, src.options().dtype(torch::kLong));
  auto out = torch::empty({k}, src.options().dtype(torch::kLong));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int threads = 256;
  const int blocks = (int)std::min<long long>((N + threads - 1) / threads, 1024);
  auto* s = reinterpret_cast<unsigned long long*>(slots.data_ptr<int64_t>());
  for (int64_t m = 1; m < k; m++) {
    fps_step<<<blocks, threads, 0, stream>>>(src.data_ptr<float>(), dist.data_ptr<float>(),
                                             m > 1 ? s + (m - 2) : s, s + (m - 1), start,
                                             m == 1 ? 1 : 0, N, dim);
  }
  fps_decode<<<(int)((k + 255) / 256), 256, 0, stream>>>(s, out.data_ptr<int64_t>(), k, start);
  return out;
}

torch::Tensor fm_fps_batched(torch::Tensor src, torch::Tensor offsets, torch::Tensor starts, torch::Tensor ks,
                             int64_t kmax, int64_t nmax) {
  TORCH_CHECK(src.is_cuda() && src.scalar_type() == torch::kFloat && src.dim() == 2, "fm_fps_batched: CUDA float32 (N, D)");
  const c10::cuda::CUDAGuard guard(src.device());
  src = src.contiguous();
  offsets = offsets.to(src.device(), torch::kLong).contiguous();
  starts = starts.to(src.device(), torch::kLong).contiguous();
  ks = ks.to(src.device(), torch::kLong).contiguous();
  const long long B = starts.size(0), dim = src.size(1);
  auto dist = torch::full({src.size(0)}, 5e4, src.options());
  auto slots = torch::zeros({std::max<int64_t>(B * kmax, 1)}, src.options().dtype(torch::kLong));
  auto out = torch::empty({B, kmax}, src.options().dtype(torch::kLong));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int threads = 256;
  const unsigned bx = (unsigned)std::min<long long>((nmax + threads - 1) / threads, 1024);
  dim3 grid(std::max(bx, 1u), (unsigned)B);
  auto* s = reinterpret_cast<unsigned long long*>(slots.data_ptr<int64_t>());
  for (int64_t m = 1; m < kmax; m++) {
    fps_step_batched<<<grid, threads, 0, stream>>>(src.data_ptr<float>(), dist.data_ptr<float>(),
        offsets.data_ptr<int64_t>(), starts.data_ptr<int64_t>(), ks.data_ptr<int64_t>(), s, m, kmax, dim);
  }
  fps_decode_batched<<<(unsigned)((B * kmax + 255) / 256), 256, 0, stream>>>(s, starts.data_ptr<int64_t>(),
      ks.data_ptr<int64_t>(), out.data_ptr<int64_t>(), B, kmax);
  return out;
}

// SATv2-opt: Hilbert code of 3-D integer grid coordinates in one launch. Same integer result as
// pointcept/models/utils/serialization/hilbert.py encode() (Skilling's transform on bit arrays): bit b of
// that code is bit (nb-1-b) here; the bit-array steps become shifts and masks on three integers.
__global__ void hilbert_encode_kernel(const int64_t* __restrict__ locs, int64_t* __restrict__ out,
                                      int64_t n, int nb) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const unsigned long long full = (nb >= 64) ? ~0ULL : ((1ULL << nb) - 1ULL);
  unsigned long long x[3];
  for (int d = 0; d < 3; ++d) x[d] = ((unsigned long long)locs[i * 3 + d]) & full;
  for (int b = 0; b < nb; ++b) {
    const unsigned long long Q = 1ULL << (nb - 1 - b);
    const unsigned long long L = Q - 1ULL;
    for (int d = 0; d < 3; ++d) {
      if (x[d] & Q) {
        x[0] ^= L;
      } else {
        const unsigned long long t = (x[0] ^ x[d]) & L;
        x[0] ^= t;
        x[d] ^= t;
      }
    }
  }
  // interleave, most significant first: position b*3+d of the 3*nb bit string
  unsigned long long g = 0ULL;
  for (int b = 0; b < nb; ++b)
    for (int d = 0; d < 3; ++d)
      g = (g << 1) | ((x[d] >> (nb - 1 - b)) & 1ULL);
  // Gray to binary (prefix xor), as gray2binary
  for (int s = 32; s > 0; s >>= 1) g ^= g >> s;
  out[i] = (int64_t)g;
}

torch::Tensor fm_hilbert_encode(torch::Tensor locs, int64_t num_bits) {
  TORCH_CHECK(locs.is_cuda() && locs.dim() == 2 && locs.size(1) == 3, "locs must be (N, 3) on CUDA");
  TORCH_CHECK(num_bits >= 1 && num_bits * 3 <= 63, "num_bits out of range");
  const at::cuda::OptionalCUDAGuard guard(device_of(locs));
  auto l = locs.to(torch::kLong).contiguous();
  const int64_t n = l.size(0);
  auto out = torch::empty({n}, l.options());
  if (n > 0) {
    const int threads = 256;
    const int64_t blocks = (n + threads - 1) / threads;
    hilbert_encode_kernel<<<(unsigned int)blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        l.data_ptr<int64_t>(), out.data_ptr<int64_t>(), n, (int)num_bits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fm_fps", &fm_fps, "Farthest point sampling, same picks as torch_cluster.fps");
  m.def("fm_fps_batched", &fm_fps_batched, "fm_fps for a batch of clouds, one launch per step");
  m.def("fm_hilbert_encode", &fm_hilbert_encode, "Hilbert code of (N, 3) grid coordinates, as pointcept hilbert.encode");
}
