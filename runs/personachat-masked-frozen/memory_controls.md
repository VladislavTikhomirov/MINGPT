# Memory controls: runs/personachat-masked-frozen/ckpt_002000.npz

196 dialogues, 392 windows of 64 tokens, 24,892 target tokens, of which 449 (1.8%) are persona-word tokens. K = 4 memory slots.

## Validation loss (nats/token)

| memory condition | all tokens | persona-word tokens | other tokens |
|---|---|---|---|
| true | 1.8380 | 5.4955 | 1.7709 |
| shuffled | 1.8387 | 5.5368 | 1.7707 |
| random | 1.8366 | 5.5445 | 1.7685 |
| zeros | 1.8344 | 5.5195 | 1.7667 |
| empty | 1.8402 | 5.5185 | 1.7726 |

## Lifts (positive = the first condition is worse than `true`), 95% CI over dialogues

| comparison | all tokens | persona-word tokens |
|---|---|---|
| headline (empty - true) | +0.0021 [-0.0004, +0.0045] | +0.0230 [-0.0052, +0.0520] |
| content-specific (shuffled - true) | +0.0006 [-0.0017, +0.0029] | +0.0413 [+0.0169, +0.0658] |
| content-free (empty - zeros) | +0.0058 [+0.0041, +0.0073] | -0.0010 [-0.0163, +0.0146] |
| vs random (random - true) | -0.0014 [-0.0032, +0.0003] | +0.0490 [+0.0244, +0.0747] |

Content-specific share of the headline lift (all tokens): 30% (+0.0006 of +0.0021).
