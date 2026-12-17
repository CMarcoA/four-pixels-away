"""Train three classifiers, then test each position on the same noisy examples."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

LABELS = ("MLP", "CNN", "CNN + shifts")


def symbols():
    shapes = torch.zeros(4, 1, 20, 20)
    shapes[0, 0, 4:16, 9:11] = 1
    shapes[1] = shapes[0].transpose(-1, -2).clone()
    axis = torch.arange(4, 16)
    shapes[2, 0, axis, axis] = shapes[2, 0, axis, 19 - axis] = 1
    shapes[3, 0, 4:16, 4:16] = 1
    shapes[3, 0, 6:14, 6:14] = 0
    return shapes


def shift(images, dy, dx):
    """Zero-fill exposed borders. Supports scalar or per-image integer offsets."""
    axis = torch.arange(images.shape[-1])
    rows = axis[None, :, None] - torch.as_tensor(dy).reshape(-1, 1, 1)
    cols = axis[None, None, :] - torch.as_tensor(dx).reshape(-1, 1, 1)
    valid = (rows >= 0) & (rows < len(axis)) & (cols >= 0) & (cols < len(axis))
    batch = torch.arange(len(images))[:, None, None]
    pixels = images[batch, 0, rows % len(axis), cols % len(axis)]
    return (pixels * valid).unsqueeze(1)


def build(index):
    if index == 0:
        return nn.Sequential(nn.Flatten(), nn.Linear(400, 96), nn.ReLU(), nn.Linear(96, 4))
    layers = []
    for start, end in ((1, 12), (12, 24)):
        layers.extend([nn.Conv2d(start, end, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)])
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(24, 4))


def sample(n, generator):
    labels = torch.arange(4).repeat_interleave(n)
    clean = symbols()[labels]
    noise = 0.18 * torch.randn(clean.shape, generator=generator)
    return clean, labels, noise


def fit(index, train, validation, epochs, seed):
    torch.manual_seed(seed)
    model = build(index)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss = nn.CrossEntropyLoss()
    order = torch.Generator().manual_seed(seed + 1)
    jitter = torch.Generator().manual_seed(seed + 2)
    history = []
    clean, y, noise = train
    x = (clean + noise).clamp(0, 1)
    vx, vy, vn = validation
    for _ in range(epochs):
        model.train()
        for ids in torch.randperm(len(y), generator=order).split(64):
            batch = x[ids]
            if index == 2:
                offsets = torch.randint(-2, 3, (2, len(ids)), generator=jitter)
                batch = shift(batch, *offsets)
            optimizer.zero_grad()
            loss(model(batch), y[ids]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            history.append(score(model, (vx + vn).clamp(0, 1), vy))
    return model, history


def score(model, x, y):
    return 100 * (model(x).argmax(1) == y).sum().item() / len(y)


@torch.no_grad()
def sweep(model, test):
    clean, labels, noise = test
    # Hold background noise fixed, moving only the geometric foreground.
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            images = (shift(clean, dy, dx) + noise).clamp(0, 1)
            yield dy, dx, score(model, images, labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--seed', type=int, default=3360)
    parser.add_argument('--out', type=Path, default=Path('runs'))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    torch.set_num_threads(2)
    rng = torch.Generator().manual_seed(args.seed)
    train, validation, test = [sample(n, rng) for n in (220, 70, 100)]
    args.out.mkdir(parents=True, exist_ok=True)
    rows, curves = [], []
    for i, name in enumerate(LABELS):
        model, history = fit(i, train, validation, args.epochs, args.seed)
        data = list(sweep(model, test))
        rows.extend((name, *point) for point in data)
        curves.extend((name, t, acc) for t, acc in enumerate(history, 1))
        print(name, sum(p.numel() for p in model.parameters()), 'parameters',
              'grid mean %.2f%%' % np.mean([p[2] for p in data]), flush=True)
    for file, headers, records in [
        ('positions', ['model', 'dy', 'dx', 'accuracy_pct'], rows),
        ('validation', ['model', 'epoch', 'accuracy_pct'], curves)
    ]:
        with (args.out / (file + '.csv')).open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(records)
    (args.out / 'settings.txt').write_text(
        f'seed={args.seed}\nepochs={args.epochs}\ntorch={torch.__version__}\n')


if __name__ == '__main__':
    main()
