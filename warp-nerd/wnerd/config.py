"""Model geometries shared by the Warp, PyTorch and JAX implementations (framework independent).

NeRD (Xu et al., CoRL 2025) predicts the next robot state from a history window of robot-centric states, contacts and
joint torques. The geometries follow the released training configurations (``train/cfg/*``, ``pretrained_models``):

* transformer: nanoGPT with ``n_layer = 6``, ``n_head = 12``, ``n_embd = 192`` (Cartpole, Pendulum) or 384 (Ant,
  ANYmal, Franka), bias-free blocks and LayerNorms, exact GELU, ``wte`` with bias, learned position embedding,
  ``lm_head`` without bias, then the output head ``Linear(E, 64) -> ReLU -> Linear(64, D_out)``; history 10.
* MLP: encoder ``[512, 256, 128]`` ReLU on the current step, then ``Linear(128, 64) -> ReLU -> Linear(64, D_out)``
  (``train/cfg/Ant/mlp.yaml``).
* LSTM: the paper ablates an LSTM but ships no configuration; we use 2 layers of 256 hidden units (no encoder) and
  the same output head, with the hidden state carried across rollout steps.

Inputs are normalized ``(x - mean) / sqrt(var + 1e-5)`` and outputs un-normalized; training minimizes the MSE of the
normalized prediction over all the steps of the window (batch 512 windows, Adam, gradient norm clipped to 1).

FlashNeRD (Arxiv 2026) geometries are in :data:`FLASH`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# (input features, output features, transformer width) of the NeRD robots
ROBOTS = {
    "cartpole": (6, 4, 192),
    "pendulum": (37, 4, 192),
    "ant": (215, 29, 384),
    "anymal": (150, 37, 384),
    "franka": (21, 14, 384),
    # parameter-matched NeRD for the FlashNeRD G1 geometry (padded G1-sized inputs / outputs)
    "g1": (128, 64, 384),
}


@dataclass
class NeRDConfig:
    d_in: int = 215
    d_out: int = 29
    n_embd: int = 384
    n_head: int = 12
    n_layer: int = 6
    T: int = 10  # history window
    block_size: int = 32  # rows of the position embedding table
    head_hidden: int = 64
    mlp_sizes: tuple = (512, 256, 128)
    lstm_hidden: int = 256
    lstm_layers: int = 2

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


def nerd_config(robot: str = "ant", **kw) -> NeRDConfig:
    d_in, d_out, e = ROBOTS[robot]
    return NeRDConfig(d_in=d_in, d_out=d_out, n_embd=e, **kw)


@dataclass
class FlashConfig:
    """FlashNeRD ``ParallelNeRD`` geometry: L parallel blocks (PaLM layout) with MQA over bounded KV caches."""

    d_in: int = 6
    d_out: int = 4
    n_head: int = 4
    head_dim: int = 64
    kv_dim: int = 64  # one key/value head (multi-query attention)
    ffn: int = 640  # SwiGLU width
    readout: int = 256
    spans: tuple = (4, 3, 3, 3)
    rms_eps: float = 1e-6
    T: int = 10  # training window / priming history

    @property
    def hidden(self) -> int:
        return self.n_head * self.head_dim

    @property
    def n_layer(self) -> int:
        return len(self.spans)

    @property
    def packed(self) -> int:  # [q | k | v | gate | r]
        return self.hidden + 2 * self.kv_dim + 2 * self.ffn

    @property
    def merged(self) -> int:  # [attention | feedforward]
        return self.hidden + self.ffn

    def num_params(self) -> int:
        C, R = self.hidden, self.readout
        n = self.d_in * C + C  # embedding
        for s in self.spans:
            n += C + C * self.packed + self.merged * C + self.n_head * s  # norm, W_in, W_out, lag bias
        n += C  # final norm
        n += (C + self.d_in) * R + R + R * self.d_out + self.d_out + self.d_in * self.d_out + self.d_out
        return n


FLASH = {
    # CartPole geometry of the FlashNeRD main results (2.69M parameters)
    "cartpole": FlashConfig(d_in=6, d_out=4, n_head=4, ffn=640, readout=256, spans=(4, 3, 3, 3)),
    # G1 / ANYmal geometry (10.7M parameters); padded G1-sized inputs and outputs
    "g1": FlashConfig(d_in=128, d_out=64, n_head=10, ffn=896, readout=192, spans=(4, 4, 4, 4)),
}
