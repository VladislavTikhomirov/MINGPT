# Memory controls: runs/personachat-masked/ckpt_002000.npz

196 dialogues, 392 windows of 64 tokens, 24,892 target tokens, of which 449 (1.8%) are persona-word tokens. K = 4 memory slots.

## Validation loss (nats/token)

| memory condition | all tokens | persona-word tokens | other tokens |
|---|---|---|---|
| true | 2.0013 | 5.7157 | 1.9331 |
| shuffled | 2.0022 | 5.7631 | 1.9331 |
| random | 1.9995 | 5.7803 | 1.9300 |
| zeros | 1.9967 | 5.7823 | 1.9271 |
| empty | 1.9955 | 5.7715 | 1.9261 |

## Lifts (positive = the first condition is worse than `true`), 95% CI over dialogues

| comparison | all tokens | persona-word tokens |
|---|---|---|
| headline (empty - true) | -0.0058 [-0.0097, -0.0020] | +0.0558 [+0.0090, +0.1122] |
| content-specific (shuffled - true) | +0.0009 [-0.0036, +0.0053] | +0.0474 [+0.0015, +0.0961] |
| content-free (empty - zeros) | -0.0012 [-0.0036, +0.0012] | -0.0108 [-0.0301, +0.0080] |
| vs random (random - true) | -0.0018 [-0.0057, +0.0018] | +0.0646 [+0.0148, +0.1207] |
