// Graph of tiny kernels: does kernel parameter size change per-node latency?
#include <cstdio>
#include <cuda_runtime.h>
template <int NB> struct P { float* a; const float* b; char pad[NB]; };
template <int NB>
__global__ void k(P<NB> p, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p.a[i] = p.a[i] * 0.999f + p.b[i] + (float)p.pad[NB - 1];
}
template <int NB>
float run(int nk, int n, float* a, float* b, cudaStream_t s) {
    cudaGraph_t g; cudaGraphExec_t ge;
    P<NB> p{}; p.a = a; p.b = b;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    for (int i = 0; i < nk; ++i) k<NB><<<(n + 255) / 256, 256, 0, s>>>(p, n);
    cudaStreamEndCapture(s, &g); cudaGraphInstantiate(&ge, g, 0);
    for (int w = 0; w < 5; ++w) cudaGraphLaunch(ge, s);
    cudaStreamSynchronize(s);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    float best = 1e9;
    for (int r = 0; r < 5; ++r) {
        cudaEventRecord(e0, s); for (int w = 0; w < 20; ++w) cudaGraphLaunch(ge, s);
        cudaEventRecord(e1, s); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); best = fmin(best, ms * 1000.f / 20 / nk);
    }
    return best;
}
int main() {
    float *a, *b; cudaStream_t s; cudaMalloc(&a, 64 << 20); cudaMalloc(&b, 64 << 20); cudaStreamCreate(&s);
    int n = 8192;
    printf("params 64B: %.2f  512B: %.2f  1.5KB: %.2f  4KB: %.2f  (us/kernel node)\n",
           run<48>(300, n, a, b, s), run<496>(300, n, a, b, s), run<1520>(300, n, a, b, s), run<4080>(300, n, a, b, s));
    return 0;
}
