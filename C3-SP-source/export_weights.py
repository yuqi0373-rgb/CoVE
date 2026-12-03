import argparse
from pathlib import Path
import torch

from c3sp import load_model, save_weights
from c3sp.model import BASE_CLASSES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=tuple(BASE_CLASSES), required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.checkpoint.resolve():
        parser.error('Output must differ from the input checkpoint')
    model = load_model(args.checkpoint, args.dataset).eval()
    for module in model.modules():
        value = getattr(module, 'num_batches_tracked', None)
        if torch.is_tensor(value):
            value.zero_()
    save_weights(model, args.output)


if __name__ == '__main__':
    main()
