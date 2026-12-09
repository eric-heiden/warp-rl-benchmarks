import numpy as np, torch, warp as wp
wp.config.quiet = True
import warp_nn.nn as wnn
torch.backends.cuda.matmul.allow_tf32 = False
rng = np.random.default_rng(0)
for kind in ("LSTMCell", "GRUCell", "RNNCell"):
    for I, H, B in [(64, 256, 300), (3, 16, 7)]:
        m = getattr(wnn, kind)(I, H); tm = getattr(torch.nn, kind)(I, H).cuda()
        with torch.no_grad():
            for name, p in tm.named_parameters():
                p.copy_(wp.to_torch(getattr(m, name).data).reshape(p.shape))
        x0 = rng.normal(size=(B, I)).astype(np.float32); h00 = rng.normal(size=(B, H)).astype(np.float32); c00 = rng.normal(size=(B, H)).astype(np.float32)
        x = wp.array(x0, device="cuda:0", requires_grad=True); h0 = wp.array(h00, device="cuda:0", requires_grad=True); c0 = wp.array(c00, device="cuda:0", requires_grad=True)
        tx = torch.tensor(x0, device="cuda", requires_grad=True); th0 = torch.tensor(h00, device="cuda", requires_grad=True); tc0 = torch.tensor(c00, device="cuda", requires_grad=True)
        g = rng.normal(size=(B, H)).astype(np.float32)
        tape = wp.Tape()
        with tape:
            out = m(x, (h0, c0)) if kind == "LSTMCell" else m(x, h0)
        o = out[0] if kind == "LSTMCell" else out
        tape.backward(grads={o: wp.array(g, device="cuda:0")})
        tout = tm(tx, (th0, tc0)) if kind == "LSTMCell" else tm(tx, th0)
        to = tout[0] if kind == "LSTMCell" else tout
        (to * torch.tensor(g, device="cuda")).sum().backward()
        e = [np.abs(o.numpy() - to.detach().cpu().numpy()).max(), np.abs(x.grad.numpy() - tx.grad.cpu().numpy()).max(), np.abs(h0.grad.numpy() - th0.grad.cpu().numpy()).max()]
        ew = max(np.abs(getattr(m, n).data.grad.numpy().reshape(p.shape) - p.grad.cpu().numpy()).max() / max(1, np.abs(p.grad.cpu().numpy()).max()) for n, p in tm.named_parameters())
        # no-tape forward (inference path)
        out2 = m(x, (h0, c0)) if kind == "LSTMCell" else m(x, h0)
        o2 = out2[0] if kind == "LSTMCell" else out2
        print(f"{kind:8s} I={I} H={H}: y={e[0]:.1e} dx={e[1]:.1e} dh={e[2]:.1e} dW={ew:.1e} infer={np.abs(o2.numpy() - to.detach().cpu().numpy()).max():.1e}")
