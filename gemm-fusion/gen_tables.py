"""Render the report tables of the CUTLASS / cuTile study from the result files (JSON with HTML fragments)."""

import json
import sys

HERE = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "tables.json"


def load(name):
    return [json.loads(line) for line in open(f"{HERE}/{name}")]


cutlass = load("results_cutlass.jsonl")
cutile = load("results_cutile.jsonl")
parts = load("results_flash_parts.jsonl")


def us(ms):
    if ms is None:
        return "–"
    v = ms * 1e3
    return f"{v:,.0f} µs" if v >= 100 else f"{v:.1f} µs"


def table(head, rows, num):
    out = ["<div class='tablewrap'><table><thead><tr>"]
    out += [f"<th class='{'num' if i in num else ''}'>{h}</th>" for i, h in enumerate(head)]
    out.append("</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>" + "".join(f"<td class='{'num' if i in num else ''}'>{c}</td>" for i, c in enumerate(r)) + "</tr>")
    return "".join(out + ["</tbody></table></div>"])


def by_name(recs, kind):
    return {r["name"]: r for r in recs if r["kind"] == kind}


LABELS = {
    "forward packed projection, 4096 rows": ("Packed projection (q, k, v, gate, up), rolling step", "4,096 × 2,688, K = 512"),
    "forward output projection, 4096 rows": ("Output projection, rolling step", "4,096 × 512, K = 1,536"),
    "forward packed projection, 65536 rows": ("Packed projection, training forward", "65,536 × 2,688, K = 512"),
    "forward output projection, 65536 rows": ("Output projection, training forward", "65,536 × 512, K = 1,536"),
    "forward readout, 65536 rows": ("Readout hidden layer, training forward", "65,536 × 256, K = 600"),
    "backward dM = dH W_out^T": ("Input gradient of the output projection", "65,536 × 1,536, K = 512"),
    "backward dZ = dP W_in^T": ("Input gradient of the packed projection", "65,536 × 512, K = 2,688"),
    "weight gradient dW_in = Z^T dP": ("Weight gradient of the packed projection (FP32 out)", "512 × 2,688, K = 65,536"),
    "weight gradient dW_out = M^T dH": ("Weight gradient of the output projection (FP32 out)", "1,536 × 512, K = 65,536"),
}
p_cl, p_ct = by_name(cutlass, "plain"), by_name(cutile, "plain")
rows = []
for name, (label, shape) in LABELS.items():
    a, b = p_cl.get(name), p_ct.get(name)
    blas = a["cublaslt_ms"]
    times = [blas, a.get("cutlass_ms"), b.get("cutile_ms") if b else None]
    best = min(t for t in times if t)
    cells = [f"<b>{us(t)}</b>" if t == best else us(t) for t in times]
    rows.append(
        [label, shape, *cells]
        + [f"{blas / t:.2f}×" if t else "–" for t in times[1:]]
    )
PLAIN = table(
    ["FlashNeRD GEMM, BF16", "M × N, K", "cuBLASLt", "CUTLASS", "cuTile", "CUTLASS vs cuBLASLt", "cuTile vs cuBLASLt"],
    rows,
    range(2, 7),
)

s_cl, s_ct = by_name(cutlass, "swiglu"), by_name(cutile, "swiglu")
rows = []
for rows_n in (1024, 4096, 16384, 65536):
    name = f"SwiGLU projection, {rows_n} rows"
    a, b = s_cl[name], s_ct[name]
    times = [a["cublaslt_gemm_ms"], a["cublaslt_plus_kernel_ms"], a["cutlass_fused_ms"], b["cutile_fused_ms"]]
    rows.append([f"{rows_n:,}"] + [us(t) for t in times] + [f"{times[1] / times[2]:.2f}×"])
SWIGLU = table(
    ["Rows", "cuBLASLt: gate and up only", "cuBLASLt + SwiGLU kernel", "CUTLASS, fused", "cuTile, fused", "CUTLASS fused vs unfused"],
    rows,
    range(1, 6),
)

fused = {r["m"]: r["cutlass_fused_ms"] for r in cutlass if r["kind"] == "swiglu"}
rows = []
summary = {}
for p in (r for r in parts if r["kind"] == "step"):
    w = p["worlds"]
    now = p["packed_gemm_ms"] + p["mix_full_ms"]
    new = p["qkv_gemm_ms"] + fused[w] + p["mix_attention_ms"]
    saved = 4 * (now - new)
    step_new = p["step_ms"] - saved
    summary[w] = (p["step_ms"], step_new)
    rows.append(
        [f"{w:,}", us(p["packed_gemm_ms"]), us(p["mix_full_ms"]), us(now), us(p["qkv_gemm_ms"]), us(fused[w]), us(p["mix_attention_ms"]), us(new),
         f"{p['step_ms']:.3f} ms", f"{step_new:.3f} ms", f"{p['step_ms'] / step_new:.2f}×"]
    )
STEP = table(
    ["Worlds", "Packed", "Attn. + SwiGLU", "Now", "q, k, v", "SwiGLU", "Attn.", "Fused", "Step", "Projected", "Speedup"],
    rows,
    range(1, 11),
)
t = next(r for r in parts if r["kind"] == "train")
bw = next(r for r in cutile if r["kind"] == "swiglu_backward")
TRAIN = {
    "dM_full": t["dM_full_gemm_ms"],
    "dM_attn": t["dM_attention_gemm_ms"],
    "q_full": t["backward_query_full_ms"],
    "q_attn": t["backward_query_attention_ms"],
    "f_full": t["forward_mix_full_ms"],
    "f_attn": t["forward_mix_attention_ms"],
    "step": t["step_ms"],
    "cutile_bwd": bw["cutile_fused_ms"],
    "cublaslt_bwd_gemm": bw["cublaslt_gemm_ms"],
    "cublaslt_bwd_unfused": bw["cublaslt_plus_kernel_ms"],
}
# all GEMMs of a training step on CUTLASS instead of cuBLASLt, per block (4 blocks) and the readout
delta = 0.0
for name in ("forward packed projection, 65536 rows", "forward output projection, 65536 rows", "backward dM = dH W_out^T",
             "backward dZ = dP W_in^T", "weight gradient dW_in = Z^T dP", "weight gradient dW_out = M^T dH"):
    r = p_cl[name]
    delta += 4 * (r["cutlass_ms"] - r["cublaslt_ms"])
TRAIN["cutlass_all_delta"] = delta
json.dump({"PLAIN": PLAIN, "SWIGLU": SWIGLU, "STEP": STEP, "TRAIN": TRAIN, "SUMMARY": summary}, open(OUT, "w"), indent=1)
print(json.dumps({"TRAIN": TRAIN, "SUMMARY": summary}, indent=1))
