"""Compile (edited) Warp-generated CUDA source for k1 with NVRTC and time it with Warp's exact launch params."""
import ctypes, glob, os, re, sys, time, warp as wp
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
CUDA_HOME = os.environ.get("CUDA_HOME", "/usr/local/cuda")
sys.path.insert(0, os.path.join(REPO, "warp-playground/bench"))
wp.config.quiet = True
wp.config.cuda_output = "cubin"
import warp_node_cost as wnc  # defines k1, a1, b1 and runs its own benchmark (fine)
nvrtc = ctypes.CDLL(os.path.join(CUDA_HOME, "lib64/libnvrtc.so.12"))
libcuda = ctypes.CDLL("libcuda.so.1")
dev = wp.get_device("cuda:0")
cmd = wp.launch(wnc.k1, wnc.n, [wnc.a1, wnc.b1], record_cmd=True)
cmd.launch(); wp.synchronize()
kname = [l for l in open(glob.glob(os.path.join(wp.config.kernel_cache_dir, "wp___main__*", "*.cu"))[0]).read().split("\n") if "k1_" in l and "cuda_kernel_forward(" in l][0].split("void ")[1].split("(")[0]
src_path = sorted(glob.glob(os.path.join(wp.config.kernel_cache_dir, "wp___main__*", "*.cu")), key=os.path.getmtime)[-1]
SRC = open(src_path).read()
def compile_cubin(src):
    prog = ctypes.c_void_p()
    assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"k.cu", 0, None, None) == 0
    opts = ["--gpu-architecture=sm_120", f"--include-path={os.path.join(os.path.dirname(wp.__file__), 'native')}", "--std=c++17", "--define-macro=NDEBUG",
            "--define-macro=WP_ENABLE_MATHDX=0", "--fmad=true", "--device-as-default-execution-space", "--extra-device-vectorization", "--restrict",
            f"--include-path={CUDA_HOME}/targets/x86_64-linux/include"]
    arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
    r = nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
    if r != 0:
        sz = ctypes.c_size_t(); nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(sz)); log = ctypes.create_string_buffer(sz.value); nvrtc.nvrtcGetProgramLog(prog, log); print(log.value.decode()[:2000]); raise SystemExit
    sz = ctypes.c_size_t(); nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
    buf = ctypes.create_string_buffer(sz.value); nvrtc.nvrtcGetCUBIN(prog, buf)
    return buf.raw
def bench(cubin, nk=300):
    mod = ctypes.c_void_p(); fn = ctypes.c_void_p()
    assert libcuda.cuModuleLoadData(ctypes.byref(mod), cubin) == 0
    assert libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, kname.encode()) == 0
    args = cmd.params_addr
    L = lambda: libcuda.cuLaunchKernel(fn, (wnc.n + 255) // 256, 1, 1, 256, 1, 1, 0, ctypes.c_void_p(dev.stream.cuda_stream), args, None)
    assert L() == 0; wp.synchronize()
    with wp.ScopedCapture() as c:
        for _ in range(nk): L()
    for _ in range(3): wp.capture_launch(c.graph)
    wp.synchronize(); best = 1e9
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(20): wp.capture_launch(c.graph)
        wp.synchronize(); best = min(best, (time.perf_counter() - t0) / 20 / nk)
    return best * 1e6
print("kernel", kname, "src", src_path)
cub = sorted(glob.glob(os.path.join(wp.config.kernel_cache_dir, "wp___main__*", "*.cubin")), key=os.path.getmtime)[-1]
print("params", [type(p).__name__ for p in cmd.params], "nparams", len(cmd.params))
print(f"warp cached cubin via raw launch: {bench(open(cub,'rb').read()):.2f} us/node")
print(f"as generated: {bench(compile_cubin(SRC)):.2f} us/node")
for name, (pat, rep) in {
    "no tile_mem": ("    wp::tile_shared_storage_t tile_mem;\n", ""),
}.items():
    print(f"{name}: {bench(compile_cubin(SRC.replace(pat, rep))):.2f} us/node")
