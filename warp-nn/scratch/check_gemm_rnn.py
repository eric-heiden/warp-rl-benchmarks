import os, numpy as np, torch, warp as wp
wp.config.quiet = True
import warp_nn.nn as wnn
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
rng = np.random.default_rng(0)
torch.manual_seed(0)
for kind in ("LSTM", "GRU", "RNN"):
    for layers, bidir, T, I, H in [(1, False, 1, 3, 16), (2, False, 5, 64, 256), (2, True, 4, 10, 32)]:
        m = getattr(wnn, kind)(I, H, num_layers=layers, bidirectional=bidir)
        tm = getattr(torch.nn, kind)(I, H, num_layers=layers, bidirectional=bidir, batch_first=True).cuda()
        with torch.no_grad():
            for name, p in tm.named_parameters():
                p.copy_(wp.to_torch(getattr(m, name).data).reshape(p.shape))
        D = 2 if bidir else 1
        B = 300
        x0 = rng.normal(size=(B, T, I)).astype(np.float32)
        h00 = rng.normal(size=(D * layers, B, H)).astype(np.float32)
        c00 = rng.normal(size=(D * layers, B, H)).astype(np.float32)
        x = wp.array(x0, device="cuda:0", requires_grad=True); tx = torch.tensor(x0, device="cuda", requires_grad=True)
        h0 = wp.array(h00, device="cuda:0", requires_grad=True); th0 = torch.tensor(h00, device="cuda", requires_grad=True)
        c0 = wp.array(c00, device="cuda:0", requires_grad=True); tc0 = torch.tensor(c00, device="cuda", requires_grad=True)
        gy = rng.normal(size=(B, T, D * H)).astype(np.float32)
        gh = rng.normal(size=(D * layers, B, H)).astype(np.float32)
        tape = wp.Tape()
        with tape:
            if kind == "LSTM":
                out, (h, c) = m(x, (h0, c0))
            else:
                out, h = m(x, h0)
        tape.backward(grads={out: wp.array(gy, device="cuda:0"), h: wp.array(gh, device="cuda:0")})
        if kind == "LSTM":
            tout, (th, tc) = tm(tx, (th0, tc0))
        else:
            tout, th = tm(tx, th0)
        (tout * torch.tensor(gy, device="cuda")).sum().add_((th * torch.tensor(gh, device="cuda")).sum()).backward()
        errs = {"out": np.abs(out.numpy() - tout.detach().cpu().numpy()).max(), "h": np.abs(h.numpy() - th.detach().cpu().numpy()).max(),
                "dx": np.abs(x.grad.numpy() - tx.grad.cpu().numpy()).max(), "dh0": np.abs(h0.grad.numpy() - th0.grad.cpu().numpy()).max()}
        if kind == "LSTM": errs["dc0"] = np.abs(c0.grad.numpy() - tc0.grad.cpu().numpy()).max()
        for name, p in tm.named_parameters():
            g = getattr(m, name).data.grad.numpy().reshape(p.shape); tg = p.grad.cpu().numpy()
            errs.setdefault("dW(rel)", 0); errs["dW(rel)"] = max(errs["dW(rel)"], np.abs(g - tg).max() / max(1.0, np.abs(tg).max()))
        print(f"{kind:4s} L={layers} {'bi' if bidir else '  '} T={T} I={I} H={H}: " + " ".join(f"{k}={v:.1e}" for k, v in errs.items()), flush=True)
