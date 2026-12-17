"""Render the visual walkthrough and the position experiment."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch

from experiment import LABELS, symbols, shift

ink = '#132c40'
teal = '#007969'
plt.rcParams.update({'text.color': ink, 'axes.labelcolor': ink, 'font.size': 11,
                     'xtick.color': ink, 'ytick.color': ink, 'axes.edgecolor': ink})
scale = LinearSegmentedColormap.from_list('score', ['#8c3141', '#f39e6b', '#fff3d6', '#65c7b5', '#005553'])
edges = LinearSegmentedColormap.from_list('edges', ['#dc6339', '#102538', '#53e2bf'])


def responses(img):
    kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(img, 1), (3, 3))
    vertical = np.sum(windows * kernel, axis=(-1, -2))
    horizontal = np.sum(windows * kernel.T, axis=(-1, -2))
    pooled = np.maximum(vertical, 0).reshape(10, 2, 10, 2).max(axis=(1, 3))
    return img, vertical, horizontal, pooled


def filters(folder):
    fig, axes = plt.subplots(2, 4, figsize=(10, 4.9), layout='constrained')
    for row, source in enumerate(symbols()[[0, 3], 0].numpy()):
        for col, a in enumerate(responses(source)):
            ax = axes[row, col]
            ax.imshow(a, cmap='gray' if col == 0 else edges, interpolation='nearest',
                      vmin=0 if col == 0 else -4, vmax=1 if col == 0 else 4)
            ax.axis('off')
    for ax, title in zip(axes[0], ['Input', 'Vertical edges', 'Horizontal edges', 'Vertical • ReLU + pool']):
        ax.set_title(title, fontsize=12)
    fig.savefig(folder / 'filters.png', dpi=165)
    plt.close(fig)


def intro(folder):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.25), layout='constrained')
    noise = torch.randn((1, 1, 20, 20), generator=torch.Generator().manual_seed(19)) * .18
    for ax, dx, label in zip(axes, [0, 2, 4], ['Centered', '2 pixels right', '4 pixels right']):
        a = shift(symbols()[2:3], 0, dx) + noise
        ax.imshow(a[0, 0], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        ax.set_title(label, weight='bold', pad=9)
        ax.axis('off')
    fig.savefig(folder / 'cross.png', dpi=165)
    plt.close(fig)


def heatmaps(source, folder):
    with (source / 'positions.csv').open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9), layout='constrained')
    for ax, name in zip(axes, LABELS):
        grid = np.full((9, 9), np.nan)
        for r in rows:
            if r['model'] == name:
                grid[int(r['dy'])+4, int(r['dx'])+4] = float(r['accuracy_pct'])
        assert np.isfinite(grid).all()
        im = ax.imshow(grid, cmap=scale, vmin=0, vmax=100)
        ax.set_xticks(range(0, 9, 2), range(-4, 5, 2))
        ax.set_yticks(range(0, 9, 2), range(-4, 5, 2))
        ax.set_xlabel('Horizontal shift (px)')
        ax.set_title(f'{name}   /   {grid.mean():.2f}% mean', weight='bold', fontsize=12, pad=12)
        ax.add_patch(plt.Rectangle((3.5, 3.5), 1, 1, fill=False, edgecolor='white', lw=2))
    axes[0].set_ylabel('Vertical shift (px)')
    fig.colorbar(im, ax=axes, location='bottom', shrink=.65, aspect=45, label='Accuracy (%)')
    fig.savefig(folder / 'positions.png', dpi=165)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=Path('results'))
    parser.add_argument('--out', type=Path, default=Path('figures'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    intro(args.out)
    filters(args.out)
    heatmaps(args.source, args.out)
