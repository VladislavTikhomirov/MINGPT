#!/usr/bin/env bash
# Full A -> B -> C pipeline. Fails fast on any step error.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
PIPELINE_LOG=runs/pipeline.log
mkdir -p runs
exec > >(tee -a "$PIPELINE_LOG") 2>&1

echo "============================================================"
echo "pipeline start: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "============================================================"

# ---------- Phase A: base retrain ----------
echo ""
echo "### [$(date +%H:%M:%S)] Phase A: base training on 16.9M tokens, drop_p=0.1, 15k steps"
$PY -u -m gpt.train \
    --corpus data/personachat_aug.txt \
    --data-stem data/pc_v2 \
    --tokenizer-dir data/pcbpe_full \
    --drop-p 0.1 --max-steps 15000 \
    --sample-prompt "<|persona|>" \
    --run-dir runs/personachat-base-v2
echo "### [$(date +%H:%M:%S)] Phase A base: DONE"

# ---------- Phase B: mem on new base ----------
echo ""
echo "### [$(date +%H:%M:%S)] Phase B: frozen-base masked mem on new base, 2000 steps"
$PY -u -m gpt.memory.train_masked \
    --base-ckpt runs/personachat-base-v2/ckpt_015000.npz \
    --tokenizer-dir data/pcbpe_full \
    --data-dir data/pc_masked_v2 \
    --persona-corpus data/personachat_full.txt \
    --run-dir runs/personachat-mem-v2 \
    --freeze-base --drop-p 0.1 --permute-facts \
    --max-steps 2000
echo "### [$(date +%H:%M:%S)] Phase B mem: DONE"

# ---------- Phase C: TinyStories prep ----------
echo ""
echo "### [$(date +%H:%M:%S)] Phase C: TinyStories prep (download + tokenize)"
$PY -u -m gpt.data.tinystories \
    --tokenizer-dir data/pcbpe_full \
    --out-stem data/tinystories
echo "### [$(date +%H:%M:%S)] Phase C tinystories prep: DONE"

# ---------- Phase C: pretrain on TinyStories ----------
echo ""
echo "### [$(date +%H:%M:%S)] Phase C: pretrain on TinyStories, 20k steps"
$PY -u -m gpt.train \
    --corpus data/personachat_aug.txt \
    --data-stem data/tinystories \
    --tokenizer-dir data/pcbpe_full \
    --drop-p 0.1 --max-steps 20000 \
    --sample-prompt "Once upon a time" \
    --run-dir runs/pretrain-tinystories
echo "### [$(date +%H:%M:%S)] Phase C pretrain: DONE"

# ---------- Phase C: finetune on PersonaChat ----------
echo ""
echo "### [$(date +%H:%M:%S)] Phase C: finetune on PersonaChat, 5000 steps"
$PY -u -m gpt.finetune \
    --pretrain-ckpt runs/pretrain-tinystories/ckpt_020000.npz \
    --tokenizer-dir data/pcbpe_full \
    --data-stem data/pc_v2 \
    --drop-p 0.1 --max-steps 5000 \
    --sample-prompt "<|persona|>" \
    --run-dir runs/finetune-personachat
echo "### [$(date +%H:%M:%S)] Phase C finetune: DONE"

# ---------- Phase C: mem on finetune ----------
echo ""
echo "### [$(date +%H:%M:%S)] Phase C: frozen-base masked mem on finetune, 2000 steps"
$PY -u -m gpt.memory.train_masked \
    --base-ckpt runs/finetune-personachat/ckpt_005000.npz \
    --tokenizer-dir data/pcbpe_full \
    --data-dir data/pc_masked_v2 \
    --persona-corpus data/personachat_full.txt \
    --run-dir runs/personachat-mem-v3 \
    --freeze-base --drop-p 0.1 --permute-facts \
    --max-steps 2000
echo "### [$(date +%H:%M:%S)] Phase C mem: DONE"

echo ""
echo "============================================================"
echo "pipeline complete: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "============================================================"
