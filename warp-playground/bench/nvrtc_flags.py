import ctypes, os, time, sys, warp as wp
wp.config.quiet = True
wp.init()
nvrtc = ctypes.CDLL(os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "lib64/libnvrtc.so.12"))
SRC = b'extern "C" __global__ void rawA(float* a, const float* b, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] = a[i] * 0.999f + b[i]; }'
def compile_cubin(opts):
    prog = ctypes.c_void_p()
    assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), SRC, b"k.cu", 0, None, None) == 0
    arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
    assert r == 0, r
    sz = ctypes.c_size_t(); nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
    buf = ctypes.create_string_buffer(sz.value); nvrtc.nvrtcGetCUBIN(prog, buf)
    return buf.raw
libcuda = ctypes.CDLL("libcuda.so.1")
dev = wp.get_device("cuda:0")
n = 8192; a = wp.zeros(n, dtype=float); b = wp.zeros(n, dtype=float)
pa, pb, pn = ctypes.c_void_p(a.ptr), ctypes.c_void_p(b.ptr), ctypes.c_int(n)
args = (ctypes.c_void_p * 3)(ctypes.addressof(pa), ctypes.addressof(pb), ctypes.addressof(pn))
def bench(cubin, nk=300):
    mod = ctypes.c_void_p(); fn = ctypes.c_void_p()
    assert libcuda.cuModuleLoadData(ctypes.byref(mod), cubin) == 0
    assert libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"rawA") == 0
    L = lambda: libcuda.cuLaunchKernel(fn, (n + 255) // 256, 1, 1, 256, 1, 1, 0, ctypes.c_void_p(dev.stream.cuda_stream), args, None)
    L(); wp.synchronize()
    with wp.ScopedCapture() as c:
        for _ in range(nk): L()
    for _ in range(3): wp.capture_launch(c.graph)
    wp.synchronize(); best = 1e9
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(20): wp.capture_launch(c.graph)
        wp.synchronize(); best = min(best, (time.perf_counter() - t0) / 20 / nk)
    return best * 1e6
base = ["--gpu-architecture=sm_120"]
warp = base + ["--std=c++17", "--define-macro=NDEBUG", "--fmad=true", "--device-as-default-execution-space", "--extra-device-vectorization", "--restrict"]
print(f"nvrtc arch only : {bench(compile_cubin(base)):.2f} us/node")
print(f"nvrtc warp flags: {bench(compile_cubin(warp)):.2f} us/node")
print(f"nvrtc -G?       : skipped")
