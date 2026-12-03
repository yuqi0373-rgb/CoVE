import argparse
import json
from pathlib import Path
import torch
from PIL import Image
from torchvision.datasets import ImageFolder

from c3sp import load_model, cosine_scores
from c3sp.data import testing_transform
from c3sp.model import BASE_CLASSES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=tuple(BASE_CLASSES), required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--support', type=Path, required=True)
    parser.add_argument('--query', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preprocessed', action='store_true')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(4)
    transform = testing_transform(args.preprocessed)
    support = ImageFolder(args.support, transform=transform)
    counts = torch.bincount(torch.tensor(support.targets))
    if len(counts) < 2 or not torch.all(counts == counts[0]):
        parser.error('Support requires at least two class folders with equal image counts')
    tensors = [support[i][0] for i in range(len(support))]
    with Image.open(args.query) as image:
        tensors.append(transform(image.convert('RGB')))
    model = load_model(args.checkpoint, args.dataset, args.device).float().eval()
    with torch.inference_mode():
        vectors = model.encode(torch.stack(tensors).to(args.device))
        parts = cosine_scores(vectors, len(counts), int(counts[0]))
        score = parts[0]+parts[1]+parts[2]
    result = dict(prediction=support.classes[int(score[0].argmax())], classes=support.classes,
                  scores=score[0].cpu().tolist())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
