import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms


ROOT = Path(__file__).resolve().parents[1]
MEAN = (.485, .456, .406)
STD = (.229, .224, .225)


def training_transform():
    return transforms.Compose([
        transforms.RandomResizedCrop(84),
        transforms.ColorJitter(brightness=.4, contrast=.4, saturation=.4),
        transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def testing_transform(preprocessed=False):
    ops = [] if preprocessed else [transforms.Resize(92), transforms.CenterCrop(84)]
    return transforms.Compose(ops+[transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def image_dataset(root, dataset, split):
    root = Path(root)
    if split == 'train':
        directory, transform = root/'train', training_transform()
    elif split == 'test':
        preprocessed = (root/'test_pre').is_dir()
        directory = root/('test_pre' if preprocessed else 'test')
        transform = testing_transform(preprocessed)
    else:
        raise ValueError('Unknown data split')
    record = json.loads((ROOT/'splits'/f'{dataset}.json').read_text())
    data = datasets.ImageFolder(directory, transform=transform)
    if data.classes != record[split]:
        raise ValueError(f'Class folders must match splits/{dataset}.json ({split})')
    return data


class EpochImages(Dataset):
    def __init__(self, data, epoch, seed):
        self.data, self.epoch, self.seed = data, epoch, seed

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        seed = (self.seed+10007*(self.epoch-1)+104729*int(index)) % 2**32
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        return self.data[int(index)]


def class_indices(data):
    labels = np.asarray(data.targets)
    return {i: np.flatnonzero(labels == i).tolist() for i in range(len(data.classes))}


def training_episodes(data, count, seed, way=10, shot=5, query=15):
    source = class_indices(data)
    if way > len(source) or min(map(len, source.values())) < shot+query:
        raise ValueError('Insufficient classes or images for training episodes')
    rng = np.random.RandomState(seed)
    rows = []
    while len(rows) < count:
        pools = {c: list(ids) for c, ids in source.items()}
        for ids in pools.values():
            rng.shuffle(ids)
        while len(pools) >= way and len(rows) < count:
            classes = list(pools)
            sizes = np.asarray([len(pools[c]) for c in classes])
            chosen = rng.choice(classes, way, replace=False, p=sizes/sizes.sum())
            row = []
            for n in (shot, query):
                for c in chosen:
                    row.extend(pools[c].pop() for _ in range(n))
            for c in chosen:
                if len(pools[c]) < shot+query:
                    del pools[c]
            rows.append(row)
    return np.asarray(rows, dtype=np.int64)


def testing_episodes(data, way, shot, count, seed=42, query=16):
    pools = class_indices(data)
    if way < 2 or way > len(pools) or shot < 1 or query < 1 or count < 1:
        raise ValueError('Invalid episode configuration')
    if min(map(len, pools.values())) < shot+query:
        raise ValueError('Insufficient images for disjoint support/query sets')
    rng = np.random.RandomState(seed+1000*way+shot)
    classes = list(pools)
    rows = []
    for _ in range(count):
        rng.shuffle(classes)
        selected = classes[:way]
        for c in selected:
            rng.shuffle(pools[c])
        support = [i for c in selected for i in pools[c][:shot]]
        queries = [i for c in selected for i in pools[c][shot:shot+query]]
        rows.append(support+queries)
    return np.asarray(rows, dtype=np.int64)


def validate_episodes(data, indices, way, shot, query=16):
    indices = np.asarray(indices)
    if indices.ndim != 2 or indices.shape[1] != way*(shot+query):
        raise ValueError('Episode indices have an incompatible shape')
    if not np.issubdtype(indices.dtype, np.integer) or indices.min() < 0 or indices.max() >= len(data):
        raise ValueError('Episode indices are out of range')
    labels = np.asarray(data.targets)
    support = labels[indices[:, :way*shot]].reshape(len(indices), way, shot)
    target = labels[indices[:, way*shot:]].reshape(len(indices), way, query)
    if not np.all(support == support[:, :, :1]) or not np.all(target == support[:, :, :1]):
        raise ValueError('Episode support/query class ordering does not match')
    if any(len(set(row.tolist())) != len(row) for row in indices):
        raise ValueError('Support/query images must not overlap within an episode')
    if any(len(set(row[:, 0].tolist())) != way for row in support):
        raise ValueError('Episode classes must be distinct')
    return indices.astype(np.int64, copy=False)


def load_episodes(path, data, way, shot, count):
    with np.load(path, allow_pickle=False) as saved:
        key = f'{way}w{shot}s'
        indices = saved[key] if key in saved else saved['indices']
        if 'sample_paths' in saved:
            current = [str(Path(p).relative_to(data.root)) for p, _ in data.samples]
            if saved['sample_paths'].tolist() != current:
                raise ValueError('Task bank image ordering differs from the current dataset')
    if len(indices) < count:
        raise ValueError('Task bank has fewer episodes than requested')
    return validate_episodes(data, indices[:count], way, shot)
