from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 1024
    ctx: int = 128
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 192

    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.1
    drop_p: float = 0.0  # applied to attention + residual outputs during training
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0

    warmup_steps: int = 100
    max_steps: int = 20000
    eval_interval: int = 250
    eval_batches: int = 20
    sample_interval: int = 1000
    sample_tokens: int = 200
    checkpoint_interval: int = 1000

    seed: int = 1337

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_head == 0, "d_model must be divisible by n_head"
        return self.d_model // self.n_head
