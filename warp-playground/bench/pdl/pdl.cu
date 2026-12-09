// Microbenchmark: chain of tiny kernels in a CUDA graph, with and without programmatic dependent launch.
#include <cstdio>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

template <int MODE>
__global__ void k(float* a, const float* b, int n) {
    if (MODE >= 1) asm volatile("griddepcontrol.wait;" ::: "memory");
    if (MODE == 2) asm volatile("griddepcontrol.launch_dependents;");
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = a[i] * 0.999f + b[i];
}

template <int MODE>
float run(int nk, int n, float* a, float* b, cudaStream_t s, bool pdl) {
    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    for (int i = 0; i < nk; ++i) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3((n + 255) / 256); cfg.blockDim = dim3(256); cfg.stream = s;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr; cfg.numAttrs = pdl ? 1 : 0;
        cudaLaunchKernelEx(&cfg, k<MODE>, (i & 1) ? a : b, (i & 1) ? b : a, n);
    }
    cudaStreamEndCapture(s, &g);
    cudaGraphInstantiate(&ge, g, 0);
    for (int w = 0; w < 5; ++w) cudaGraphLaunch(ge, s);
    cudaStreamSynchronize(s);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    float best = 1e9;
    for (int r = 0; r < 5; ++r) {
        cudaEventRecord(e0, s);
        for (int w = 0; w < 20; ++w) cudaGraphLaunch(ge, s);
        cudaEventRecord(e1, s); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); best = fmin(best, ms * 1000.f / 20 / nk);
    }
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    return best;
}

int main() {
    int nk = 300;
    float *a, *b; cudaStream_t s;
    CK(cudaMalloc(&a, 64 << 20)); CK(cudaMalloc(&b, 64 << 20)); CK(cudaStreamCreate(&s));
    for (int n : {4096, 8192 * 2, 4096 * 32, 4096 * 256}) {
        float t0 = run<0>(nk, n, a, b, s, false);
        float t1 = run<1>(nk, n, a, b, s, true);
        float t2 = run<2>(nk, n, a, b, s, true);
        printf("n=%8d  plain %.2f us/kernel   pdl+wait %.2f   pdl+wait+trigger %.2f\n", n, t0, t1, t2);
    }
    CK(cudaGetLastError());
    return 0;
}
