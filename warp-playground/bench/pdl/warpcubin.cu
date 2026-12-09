// Launch Warp's own compiled k1 kernel (from its cubin) in a raw CUDA graph.
#include <cstdio>
#include <cuda.h>
#include <cuda_runtime.h>
struct arr { float* data; float* grad; int shape[4]; int strides[4]; int ndim; };
struct lb { unsigned shape[1]; size_t size; size_t coord_mult; };
int main(int argc, char** argv) {
    cudaFree(0);
    CUmodule mod; CUfunction f;
    if (cuModuleLoad(&mod, argv[1]) != CUDA_SUCCESS) { printf("load failed\n"); return 1; }
    if (cuModuleGetFunction(&f, mod, argv[2]) != CUDA_SUCCESS) { printf("getfunc failed\n"); return 1; }
    int n = 8192; float *a, *b; cudaMalloc(&a, n * 4); cudaMalloc(&b, n * 4);
    arr aa{a, nullptr, {n}, {4}, 1}, bb{b, nullptr, {n}, {4}, 1}; lb d{{(unsigned)n}, (size_t)n, 1};
    void* args[] = {&d, &aa, &bb};
    cudaStream_t s; cudaStreamCreate(&s);
    cudaGraph_t g; cudaGraphExec_t ge; int nk = 300;
    CUresult lr = cuLaunchKernel(f, (n + 255) / 256, 1, 1, 256, 1, 1, 0, s, args, 0); printf("first launch rc %d\n", (int)lr); cudaStreamSynchronize(s);
    cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    for (int i = 0; i < nk; ++i) cuLaunchKernel(f, (n + 255) / 256, 1, 1, 256, 1, 1, 0, s, args, 0);
    printf("capture: %s\n", cudaGetErrorString(cudaStreamEndCapture(s, &g))); printf("inst: %s\n", cudaGetErrorString(cudaGraphInstantiate(&ge, g, 0)));
    for (int w = 0; w < 5; ++w) cudaGraphLaunch(ge, s);
    cudaStreamSynchronize(s);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); float best = 1e9;
    for (int r = 0; r < 5; ++r) { cudaEventRecord(e0, s); for (int w = 0; w < 20; ++w) cudaGraphLaunch(ge, s); cudaEventRecord(e1, s); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); best = fmin(best, ms * 1000.f / 20 / nk); }
    printf("warp cubin kernel in raw graph: %.2f us/node (%s)\n", best, cudaGetErrorString(cudaGetLastError()));
    return 0;
}
