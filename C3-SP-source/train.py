import argparse
import math
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import torch

from c3sp.model import BASE_CLASSES
from c3sp.training import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=tuple(BASE_CLASSES), required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=800)
    parser.add_argument('--episodes-per-epoch', type=int)
    parser.add_argument('--lr', type=float, default=.1)
    parser.add_argument('--weight-decay', type=float, default=.0005)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.workers < 0 or args.threads < 1 or not 0 <= args.seed < 2**32:
        parser.error('Invalid epoch count, workers, threads or seed')
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error('Invalid optimizer configuration')
    if args.episodes_per_epoch is not None and args.episodes_per_epoch < 1:
        parser.error('episodes-per-epoch must be positive')
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    train(args)


if __name__ == '__main__':
    main()
