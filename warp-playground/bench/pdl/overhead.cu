// Which part of Warp's kernel prologue costs graph-node latency?
#include <cstdio>
#include <cuda_runtime.h>
struct arr { float* data; float* grad; int shape[4]; int strides[4]; int ndim; };
struct lb { unsigned shape[1]; size_t size; size_t coord_mult; };
__global__ void A(float* a, const float* b, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] = a[i] * 0.999f + b[i]; }
__global__ void B(lb dim, arr a, arr b) {  // grid-stride size_t loop + strided address
    for (size_t idx = (size_t)blockDim.x * blockIdx.x + threadIdx.x; idx < dim.size; idx += (size_t)blockDim.x * gridDim.x) {
        size_t lin = idx; if (dim.coord_mult > 1) lin /= dim.coord_mult; int i = (int)lin;
        float* pa = (float*)((char*)a.data + (size_t)i * a.strides[0]); const float* pb = (const float*)((char*)b.data + (size_t)i * b.strides[0]);
        *pa = *pa * 0.999f + *pb;
    }
}
__global__ void C(lb dim, arr a, arr b) {  // B + Warp's per-thread __shared__ tile allocator init
    __shared__ unsigned smem_base[256];
    for (size_t idx = (size_t)blockDim.x * blockIdx.x + threadIdx.x; idx < dim.size; idx += (size_t)blockDim.x * gridDim.x) {
        smem_base[threadIdx.x] = 0;
        size_t lin = idx; if (dim.coord_mult > 1) lin /= dim.coord_mult; int i = (int)lin;
        float* pa = (float*)((char*)a.data + (size_t)i * a.strides[0]); const float* pb = (const float*)((char*)b.data + (size_t)i * b.strides[0]);
        *pa = *pa * 0.999f + *pb;
    }
}
__global__ void D(lb dim, arr a, arr b) {  // C with a shared-memory store the compiler cannot drop
    __shared__ unsigned smem_base[320];
    volatile unsigned* vs = smem_base;
    for (size_t idx = (size_t)blockDim.x * blockIdx.x + threadIdx.x; idx < dim.size; idx += (size_t)blockDim.x * gridDim.x) {
        vs[threadIdx.x] = 0;
        size_t lin = idx; if (dim.coord_mult > 1) lin /= dim.coord_mult; int i = (int)lin;
        float* pa = (float*)((char*)a.data + (size_t)i * a.strides[0]); const float* pb = (const float*)((char*)b.data + (size_t)i * b.strides[0]);
        *pa = *pa * 0.999f + *pb;
    }
}
template <typename F> float run(F launch, cudaStream_t s, int nk = 300) {
    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    for (int i = 0; i < nk; ++i) launch();
    cudaStreamEndCapture(s, &g); cudaGraphInstantiate(&ge, g, 0);
    for (int w = 0; w < 5; ++w) cudaGraphLaunch(ge, s);
    cudaStreamSynchronize(s);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); float best = 1e9;
    for (int r = 0; r < 5; ++r) { cudaEventRecord(e0, s); for (int w = 0; w < 20; ++w) cudaGraphLaunch(ge, s); cudaEventRecord(e1, s); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); best = fmin(best, ms * 1000.f / 20 / nk); }
    return best;
}
int main() {
    int n = 8192; float *a, *b; cudaStream_t s; cudaMalloc(&a, n * 4); cudaMalloc(&b, n * 4); cudaStreamCreate(&s);
    arr aa{a, nullptr, {n}, {4}, 1}, bb{b, nullptr, {n}, {4}, 1}; lb d{{(unsigned)n}, (size_t)n, 1};
    int g = (n + 255) / 256;
    printf("A raw            %.2f us/node\n", run([&] { A<<<g, 256, 0, s>>>(a, b, n); }, s));
    printf("B gridstride+arr %.2f us/node\n", run([&] { B<<<g, 256, 0, s>>>(d, aa, bb); }, s));
    printf("C B+smem init    %.2f us/node\n", run([&] { C<<<g, 256, 0, s>>>(d, aa, bb); }, s));
    printf("D static smem    %.2f us/node\n", run([&] { D<<<g, 256, 0, s>>>(d, aa, bb); }, s));
    cudaFuncSetAttribute(C, cudaFuncAttributeMaxDynamicSharedMemorySize, 0);
    printf("C maxdyn=0       %.2f us/node\n", run([&] { C<<<g, 256, 0, s>>>(d, aa, bb); }, s));
    // Warp-style: launch through the driver API with a void** argument array
    void* args[] = {&d, &aa, &bb};
    printf("C cudaLaunchKernel(args) %.2f us/node\n", run([&] { cudaLaunchKernel((void*)C, dim3(g), dim3(256), args, 0, s); }, s));
    lb d2{{(unsigned)n}, (size_t)n, 1}; arr x[40]; for (auto& e : x) e = aa;
    printf("C (1 KB params)  %.2f us/node\n", run([&] { C<<<g, 256, 0, s>>>(d2, aa, bb); }, s));
    return 0;
}
