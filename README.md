# MINGPT: a GPT with an external memory, built from scratch in NumPy

A 3.5M-parameter GPT-style language model written from first principles in NumPy (tokenizer, forward and backward passes, optimiser), plus a cross-attention memory adapter. The adapter is used to study one question:

**When a language model is given an external memory, does it actually read it?**

Short answer from the experiments so far: mostly not. On PersonaChat, most of the adapter's reduction in validation loss is *content-free*. It appears whether the memory holds the right persona facts, another speaker's facts, or zero vectors. The model does read memory content, but only on the 1.8% of tokens that name persona facts, and an average loss or perplexity hides that effect.

This repo is the testbed for a preprint in preparation on memory shortcuts.

---

## What is implemented

Everything runs on NumPy and the Python standard library. matplotlib is used only for plots.

| Component | Files |
| --- | --- |
| Byte-level BPE tokenizer with reserved special tokens | `gpt/tokenizer/` |
| Token and positional embeddings, LayerNorm, GELU, causal multi-head self-attention, FFN, cross-entropy, dropout: each with a hand-written backward pass | `gpt/nn/` |
| AdamW, linear warmup and cosine decay, gradient clipping | `gpt/optim/adamw.py`, `gpt/train.py` |
| Multi-head cross-attention (no causal mask, empty-context short-circuit, optional wider inner dimension) | `gpt/nn/cross_attention.py` |
| Dual-pathway block: self-attention, then a zero-initialised cross-attention "slow pathway" over memory, then the FFN | `gpt/nn/dual_block.py`, `gpt/memory/mem_gpt.py` |
| Persona knowledge graph (node table, dense adjacency) and hybrid retrieval (entity match, 1-hop expansion, embedding re-rank) | `gpt/memory/graph.py`, `retrieval.py`, `entity.py`, `build_graph.py` |
| Elastic Weight Consolidation (empirical Fisher) | `gpt/memory/ewc.py` |
| Memory controls with bootstrap confidence intervals | `gpt/viz/memory_controls.py` |

**Gradient checks.** Every backward pass is unit-tested against central-difference numerical gradients (eps = 1e-5, max absolute error < 1e-6). See `tests/test_grads.py`, `tests/test_cross_attention_grad.py` and `tests/test_ewc_grad.py`.

**Identity at initialisation.** The adapter's output projection is zero-initialised, so the memory model is exactly the base model at step 0. This is tested in `tests/test_mem_gpt_identity.py`.

## Model

| | |
| --- | --- |
| Parameters | 3.48M base + 0.89M memory adapter |
| Layers / heads / d_model | 6 / 6 / 192 |
| Context | 128 tokens (base), 64 tokens (memory runs) |
| Vocabulary | 2,048 BPE tokens |
| Optimiser | AdamW, lr 3e-4, weight decay 0.1, betas (0.9, 0.95), gradient clip 1.0, 100 warmup steps |

## Experiments

### Data

PersonaChat (`train_self_original`). For the memory experiments, each dialogue's persona block is **removed from the token stream**, and its facts are supplied only as K = 4 memory slots (graph-node embeddings). The only way to predict persona-dependent tokens is therefore to read memory. Splits: 1,889 training dialogues and 196 validation dialogues.

### 1. First design: a null result (`runs/personachat-mem`, `runs/personachat-mem-control`)

The persona stayed in the input, `<MEM>` markers were inserted after persona mentions, K random graph nodes were sampled as memory each batch, and EWC anchored the base weights. Self-attention could already see the persona, so the model had no reason to use memory, and the memory run showed no measurable benefit over the control. This motivated the persona-masked design.

### 2. Persona-masked training

- `runs/personachat-masked`: the whole model trains.
- `runs/personachat-masked-frozen`: the base is frozen and only the adapter trains. This is a diagnostic, because any change must come through memory.

### 3. Memory controls

The same validation windows (every target token of all 196 dialogues, 24,892 tokens) are scored under five memory conditions:

| Condition | Memory contents |
| --- | --- |
| `true` | the dialogue's own persona facts |
| `shuffled` | the facts of a different dialogue |
| `random` | K random graph nodes |
| `zeros` | K zero vectors: a memory is present but carries no content |
| `empty` | K = 0: the adapter short-circuits to zero |

Differences in validation loss (nats/token) isolate what the adapter does. Positive means the first condition is worse than `true`. 95% CIs come from bootstrapping over dialogues. Losses are also split out for the 449 **persona-word tokens** (1.8% of the total) whose text matches a word from the dialogue's persona facts.

**Frozen base** (`runs/personachat-masked-frozen/memory_controls.md`):

| Comparison | All tokens | Persona-word tokens |
| --- | --- | --- |
| Headline lift (`empty - true`) | +0.0021 [-0.0004, +0.0045] | +0.0230 [-0.0052, +0.0520] |
| Content-specific (`shuffled - true`) | +0.0006 [-0.0017, +0.0029] | **+0.0413 [+0.0169, +0.0658]** |
| Content-free (`empty - zeros`) | **+0.0058 [+0.0041, +0.0073]** | -0.0010 [-0.0163, +0.0146] |
| vs random (`random - true`) | -0.0014 [-0.0032, +0.0003] | +0.0490 [+0.0244, +0.0747] |

How to read it:

- **Most of the effect on overall loss is content-free.** Four zero vectors give *lower* overall loss than the true facts (1.8344 vs 1.8380 nats/token). The adapter has learned a bias that fires whenever any memory is present.
- **Content is read, but only where it matters.** On persona-word tokens, swapping in another dialogue's facts costs +0.041 nats/token, and the CI excludes zero. On all tokens the same comparison is not significant, because 98% of tokens do not depend on the persona.
- **Only 30% of the headline lift is content-specific.** A plain "memory on vs off" comparison overstates how much the model uses memory.

**Full model trained** (`runs/personachat-masked/memory_controls.md`): memory makes overall loss *worse* (headline -0.0058 [-0.0097, -0.0020]) while still helping persona-word tokens (+0.0558 [+0.0090, +0.1122]). Validation loss with memory also rose over training (1.96 to 2.17 nats/token), so freely fine-tuning the base damages it.

### 4. Adapter width (`runs/masked-frozen-mult2`, `runs/masked-frozen-mult4`)

Memory lift at step 2000, from the training-time evaluation on the frozen base:

| Adapter | Parameters | Lift (`no context - with context`, nats/token) |
| --- | --- | --- |
| 1x | 0.89M | 0.0108 (about 1.1% perplexity) |
| 2x | 1.78M | 0.0083 |
| 4x | 3.56M | 0.0039 |

Wider adapters give *less* lift, so the gain is not simply extra capacity. See `runs/graphs/adapter_scaling_comparison.png`.

These training-time numbers use 20 sampled validation batches. The controls in section 3 score every validation token and are the numbers to trust. That is why the 1x headline is 0.0108 here and 0.0021 there.

### Limitations

- **One training seed.** All runs use seed 1337. CIs reflect variation across validation dialogues, not across training runs.
- **Small model and dataset.** 3.5M parameters and about 1.9k training dialogues.
- **Lexical persona-word mask.** Words are rebuilt from BPE pieces and matched exactly or up to a short suffix (dog/dogs).
- **Mismatched-memory training is not implemented yet.** This is the planned fix for the shortcut. `--permute-facts` only shuffles the *order* of a dialogue's own facts.

## Running it

Requires Python 3.10+.

```bash
pip install numpy matplotlib pytest

# gradient checks and unit tests
python -m pytest tests

# sanity check: overfit a single batch
python -m gpt.train --overfit

# persona-masked memory training on top of a base checkpoint
# (add --freeze-base to train only the adapter, --adapter-mult 2|4 to widen it)
python -m gpt.memory.train_masked \
  --base-ckpt runs/personachat-base/ckpt_002000.npz \
  --data-dir data/personachat_masked \
  --run-dir runs/personachat-masked \
  --ctx 64 --k-context 4 --lr 3e-4 --max-steps 2000

# memory controls (writes memory_controls.md and .json next to the checkpoint)
python -m gpt.viz.memory_controls runs/personachat-masked-frozen/ckpt_002000.npz
```

`scripts/pipeline.sh` runs the next round end to end: base retraining on the augmented corpus, frozen-base memory training, and TinyStories pretraining followed by PersonaChat fine-tuning.

## Repository layout

```
gpt/
  nn/          layers, each with forward and backward
  optim/       AdamW
  tokenizer/   byte-level BPE
  data/        PersonaChat, persona-masked and TinyStories preprocessing
  memory/      memory model, graph, retrieval, EWC, training loops
  viz/         plots, memory controls, persona-consistency eval
tests/         numerical gradient checks and unit tests
runs/          configs, logs, control results and plots for each run
data/          tokenizers and preprocessed PersonaChat
```
