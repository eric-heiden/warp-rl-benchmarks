import json
import sys

for line in open(sys.argv[1]):
    r = json.loads(line)
    lib = "cutlass" if "cutlass_ms" in r or "cutlass_fused_ms" in r else "cutile"
    if r["kind"] == "plain":
        t = r.get(f"{lib}_ms")
        ratio = r["cublaslt_ms"] / t if t else 0
        print(f"{r['name'][:44]:44s} cuBLASLt {r['cublaslt_ms'] * 1e3:8.1f} us  {lib} {(t or 0) * 1e3:8.1f} us  {r.get(f'{lib}_tile')}  cuBLASLt/lib {ratio:.2f}")
    else:
        t = r.get(f"{lib}_fused_ms")
        print(f"{r['name'][:44]:44s} GEMM {r['cublaslt_gemm_ms'] * 1e3:7.1f}  GEMM+kernel {r['cublaslt_plus_kernel_ms'] * 1e3:7.1f}  {lib} fused {(t or 0) * 1e3:7.1f}  {r.get(f'{lib}_tile')}")
