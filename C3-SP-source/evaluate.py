import argparse
import json
from pathlib import Path
import numpy as np
import torch

from c3sp import load_model
from c3sp.model import BASE_CLASSES
from c3sp.data import image_dataset, testing_episodes, load_episodes
from c3sp.evaluation import encode, evaluate_vectors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=tuple(BASE_CLASSES), required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--way', type=int, default=5)
    parser.add_argument('--shot', type=int, choices=(1, 5), default=1)
    parser.add_argument('--episodes', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tasks', type=Path)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.way < 2 or args.episodes < 1 or args.batch_size < 1 or args.workers < 0 or args.threads < 1:
        parser.error('Invalid evaluation configuration')
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    data = image_dataset(args.data_root, args.dataset, 'test')
    ids = (load_episodes(args.tasks, data, args.way, args.shot, args.episodes) if args.tasks else
           testing_episodes(data, args.way, args.shot, args.episodes, args.seed))
    model = load_model(args.checkpoint, args.dataset, args.device).float().eval()
    vectors = encode(model, data, args.batch_size, args.workers)
    result, predictions, accuracies = evaluate_vectors(vectors, ids, args.way, args.shot)
    args.output.mkdir(parents=True, exist_ok=True)
    result.update(dataset=args.dataset, class_order=data.classes)
    (args.output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    relative = [str(Path(p).relative_to(data.root)) for p, _ in data.samples]
    np.savez_compressed(args.output/'episodes.npz', indices=ids, predictions=predictions,
                        episode_accuracy=accuracies, sample_paths=np.asarray(relative))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
