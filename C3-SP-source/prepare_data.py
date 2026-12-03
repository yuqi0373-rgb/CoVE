import argparse
from pathlib import Path
from PIL import Image
from torchvision.transforms import Compose, Resize, CenterCrop

from c3sp.model import BASE_CLASSES
from c3sp.data import image_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=tuple(BASE_CLASSES), required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    args = parser.parse_args()
    source = args.data_root/'test'
    output = args.data_root/'test_pre'
    if output.exists():
        raise FileExistsError('test_pre already exists')
    data = image_dataset(args.data_root, args.dataset, 'test')
    transform = Compose([Resize(92), CenterCrop(84)])
    temporary = args.data_root/'test_pre.tmp'
    if temporary.exists():
        raise FileExistsError('test_pre.tmp already exists; inspect the incomplete cache first')
    paths = [(Path(p), temporary/Path(p).relative_to(source).with_suffix('.png')) for p, _ in data.samples]
    targets = [dst for _, dst in paths]
    if len(set(targets)) != len(targets):
        raise ValueError('Input filenames would create duplicate PNG paths')
    for src, dst in paths:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            transform(im.convert('RGB')).save(dst)
    temporary.replace(output)
    print(f'Prepared {len(paths)} deterministic test crops in {output}', flush=True)


if __name__ == '__main__':
    main()
