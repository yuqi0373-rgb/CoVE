import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpoint import counters, restore_counters, save_weights
from .data import image_dataset, EpochImages, training_episodes, ROOT
from .losses import training_loss
from .model import C3SP


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def random_state():
    state = np.random.get_state()
    return dict(python=random.getstate(), numpy=(state[0], torch.from_numpy(state[1].astype(np.int64)), *state[2:]),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_random_state(state):
    random.setstate(state['python'])
    x = state['numpy']
    np.random.set_state((x[0], x[1].cpu().numpy().astype(np.uint32), *x[2:]))
    torch.set_rng_state(state['torch'])
    if torch.cuda.is_available() and state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def train(args):
    settings = json.loads((ROOT/'configs'/f'{args.dataset}.json').read_text())
    settings.update(dataset=args.dataset, seed=args.seed, lr=args.lr, weight_decay=args.weight_decay,
                    episodes_per_epoch=args.episodes_per_epoch or settings['episodes_per_epoch'], workers=args.workers)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    seed_all(args.seed)
    data = image_dataset(args.data_root, args.dataset, 'train')
    model = C3SP(args.dataset).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=.9, nesterov=True,
                          weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=400, gamma=.1)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    start, history = 0, []
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=True)
        if saved.get('format') != 'c3sp_training_v1' or saved['settings'] != settings:
            raise ValueError('Resume requires a matching checkpoint from this training entry point')
        model.load_state_dict(saved['model'], strict=True)
        opt.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        restore_counters(model, saved['backbone_counters'])
        restore_random_state(saved['rng'])
        start, history = saved['epoch'], saved['history']
        if start >= args.epochs:
            raise ValueError('Requested epoch budget has already been completed')
        del saved
    elif (output/'last.pt').exists() or (output/'model.pt').exists():
        raise FileExistsError('Use an empty output directory or explicitly resume last.pt')
    (output/'config.json').write_text(json.dumps(dict(settings, epochs=args.epochs), indent=2)+'\n')
    way, shot, query = settings['way'], settings['shot'], settings['query']
    target = torch.arange(way, device=device).repeat_interleave(query)
    for epoch in range(start+1, args.epochs+1):
        seed_all(args.seed+10007*(epoch-1))
        rows = training_episodes(data, settings['episodes_per_epoch'], args.seed+10007*(epoch-1), way, shot, query)
        loader = DataLoader(EpochImages(data, epoch, args.seed), batch_sampler=rows.tolist(),
                            num_workers=args.workers, pin_memory=device.type == 'cuda')
        model.train()
        losses = []
        lr = opt.param_groups[0]['lr']
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == 'cuda' and settings['precision'] == 'bf16'):
                loss = training_loss(model(images, way, shot), target, labels,
                                     settings['loss_scale'], settings['intra'], settings['inter'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        row = dict(epoch=epoch, loss=float(np.mean(losses)), lr=lr, updates=len(losses))
        history.append(row)
        temporary = output/'last.pt.tmp'
        torch.save(dict(format='c3sp_training_v1', model=model.state_dict(), optimizer=opt.state_dict(),
                        scheduler=scheduler.state_dict(), epoch=epoch, settings=settings, history=history,
                        rng=random_state(), backbone_counters=counters(model)), temporary)
        temporary.replace(output/'last.pt')
        (output/'history.json').write_text(json.dumps(history, indent=2)+'\n')
        print(f'{epoch}/{args.epochs} loss={row["loss"]:.6f} lr={lr:g} episodes={len(losses)}', flush=True)
    save_weights(model, output/'model.pt')
