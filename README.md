# Transformer from stones

An encoder-decoder Transformer built from individual PyTorch layers. A small
sequence-reversal task makes embeddings, attention, masking and decoding runnable
without downloading a dataset or a pretrained model.

## Run

Use Python 3.11 or 3.12.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest
python -m pytest -q
python train.py --steps 600 --seed 42
```

Outputs include a checkpoint, learning curve and generated examples in
`outputs/reversal/`. Training uses CPU and one thread.

## The example

The model reads four tokens and generates them in reverse order. Training and
test sequences are disjoint, with the same ten-token vocabulary. The default has
**43,300 parameters**: two encoder and decoder blocks, width 32, four attention
heads and feed-forward width 64. It uses pre-normalization and log probabilities.
Layer normalization learns one shared scale and bias; the paper uses per-feature
parameters. The saved run and parameter count describe this teaching variant.

The [saved CPU run](examples/reversal/report.json) reached **497/512 correct tokens**
and **119/128 complete sequences** after 600 updates. The
[learning curve](examples/reversal/learning_curve.csv) and checkpoint are included.
This is a teaching task; it does not measure translation or language-model quality.

## Follow the implementation

1. [`model.py`](model.py): scaled embeddings, sinusoidal positions, multi-head
   attention, residual blocks and vocabulary projection.
2. [`train.py`](train.py): shifted targets, lower-triangular masks and greedy decoding.
3. [`tests/test_model.py`](tests/test_model.py): attention values, shapes,
   gradient flow and independence from future target tokens.

`encode`, `decode` and `project` expose the three steps of inference. Mask value
`True` permits attention; each query must have at least one permitted key.

Based on [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
