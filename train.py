"""Train an encoder-decoder Transformer to reverse four-token sequences."""

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from model import build_transformer


def causal_mask(length):
    return torch.ones(1, 1, length, length, dtype=torch.bool).tril()


def make_data(seed, count, excluded=()):
    generator = torch.Generator().manual_seed(seed)
    sequences = set()
    forbidden = set(excluded)
    while len(sequences) < count:
        item = tuple(torch.randint(2, 12, (4,), generator=generator).tolist())
        if item not in forbidden:
            sequences.add(item)
    return torch.tensor(sorted(sequences))


@torch.no_grad()
def generate(model, source):
    model.eval()
    encoded = model.encode(source, None)
    target = torch.ones((len(source), 1), dtype=torch.long)
    for _ in range(4):
        logits = model.project(
            model.decode(encoded, None, target, causal_mask(target.shape[1]))
        )
        target = torch.cat([target, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    return target[:, 1:]


def train(steps, seed, output):
    if steps < 1:
        raise ValueError("steps must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    train_x = make_data(seed, 512)
    test_x = make_data(seed + 1, 128, map(tuple, train_x.tolist()))
    model = build_transformer(12, 12, 4, 5, d_model=32, N=2, h=4, dropout=0.0, d_ff=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history = []
    for step in range(1, steps + 1):
        model.train()
        x = train_x[torch.randint(len(train_x), (32,))]
        y = x.flip(1)
        shifted = torch.cat(
            [torch.ones((len(x), 1), dtype=torch.long), y[:, :-1]], dim=1
        )
        memory = model.encode(x, None)
        logits = model.project(model.decode(memory, None, shifted, causal_mask(4)))
        loss = F.nll_loss(logits.reshape(-1, 12), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == steps:
            history.append({"step": step, "train_nll": loss.item()})
    predicted = generate(model, test_x)
    report = {
        "task": "four-token reversal; held-out sequences, same vocabulary",
        "config": {
            "seed": seed,
            "steps": steps,
            "train_sequences": 512,
            "test_sequences": 128,
            "batch_size": 32,
            "lr": 0.001,
            "d_model": 32,
            "layers": 2,
            "heads": 4,
            "d_ff": 64,
            "dropout": 0.0,
        },
        "parameters": sum(p.numel() for p in model.parameters()),
        "token_accuracy": (predicted == test_x.flip(1)).float().mean().item(),
        "exact_sequence_accuracy": (predicted == test_x.flip(1))
        .all(1)
        .float()
        .mean()
        .item(),
        "torch_version": torch.__version__,
        "examples": [
            {
                "input": x.tolist(),
                "expected": x.flip(0).tolist(),
                "generated": y.tolist(),
            }
            for x, y in zip(test_x[:8], predicted[:8])
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output / "learning_curve.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", "train_nll"])
        writer.writeheader()
        writer.writerows(history)
    torch.save(
        {"state_dict": model.state_dict(), "config": report["config"]},
        output / "checkpoint.pt",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/reversal"))
    args = parser.parse_args()
    train(args.steps, args.seed, args.output)
