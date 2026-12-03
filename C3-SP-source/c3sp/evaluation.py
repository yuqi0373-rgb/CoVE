import math
import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpoint import counters, restore_counters
from .model import normalize


@torch.inference_mode()
def encode(model, data, batch_size=64, workers=6):
    model.eval()
    values = [[], [], []]
    saved = counters(model)
    device = next(model.parameters()).device
    try:
        for images, _ in DataLoader(data, batch_size=batch_size, shuffle=False, num_workers=workers):
            for out, vector in zip(values, model.encode(images.to(device))):
                out.append(vector)
        return tuple(torch.cat(v) for v in values)
    finally:
        restore_counters(model, saved)


@torch.inference_mode()
def evaluate_vectors(vectors, indices, way, shot, query=16):
    device = vectors[0].device
    target = torch.arange(way, device=device).repeat_interleave(query)
    predictions, accuracies = [], []
    chunk = 4 if way > 5 else 32
    for start in range(0, len(indices), chunk):
        ids = torch.as_tensor(indices[start:start+chunk], device=device)
        cos = []
        for vector in vectors:
            selected = vector[ids]
            prototypes = selected[:, :way*shot].reshape(len(ids), way, shot, 640).mean(2)
            cos.append(normalize(selected[:, way*shot:])@normalize(prototypes).transpose(-1, -2))
        score = cos[1]+cos[2]+cos[0]
        pred = score.argmax(-1)
        predictions.append(pred.cpu().numpy().astype(np.int16))
        accuracies.append(((pred == target).float().mean(-1)*100).cpu().numpy())
    predictions = np.concatenate(predictions)
    accuracies = np.concatenate(accuracies)
    ci = 1.96*float(accuracies.std(ddof=1))/math.sqrt(len(accuracies)) if len(accuracies) > 1 else 0.
    return dict(accuracy=float(accuracies.mean()), ci95_halfwidth=ci, episodes=len(indices),
                way=way, shot=shot, query_per_class=query), predictions, accuracies
