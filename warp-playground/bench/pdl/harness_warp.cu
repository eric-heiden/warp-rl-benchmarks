// Compile Warp's generated module source with nvcc and time its kernel in a raw CUDA graph.
#include WARP_GEN
#include <cstdio>
int main() {
    int n = 8192; float *a, *b; cudaMalloc(&a, n * 4); cudaMalloc(&b, n * 4); cudaMemset(a, 0, n * 4); cudaMemset(b, 0, n * 4);
    wp::array_t<wp::float32> aa(a, n), bb(b, n);
    wp::launch_bounds_t<1> d; d.shape[0] = n; d.size = n; d.coord_mult = 1;
    cudaStream_t s; cudaStreamCreate(&s);
    cudaGraph_t g; cudaGraphExec_t ge; int nk = 300;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    for (int i = 0; i < nk; ++i) KERNEL<<<(n + 255) / 256, 256, 0, s>>>(d, aa, bb);
    cudaStreamEndCapture(s, &g); cudaGraphInstantiate(&ge, g, 0);
    for (int w = 0; w < 5; ++w) cudaGraphLaunch(ge, s);
    cudaStreamSynchronize(s);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); float best = 1e9;
    for (int r = 0; r < 5; ++r) { cudaEventRecord(e0, s); for (int w = 0; w < 20; ++w) cudaGraphLaunch(ge, s); cudaEventRecord(e1, s); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1); best = fmin(best, ms * 1000.f / 20 / nk); }
    printf("warp-generated kernel compiled by nvcc: %.2f us/node (%s)\n", best, cudaGetErrorString(cudaGetLastError()));
}
