extern "C" __global__ void rawA(float* a, const float* b, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] = a[i] * 0.999f + b[i]; }
