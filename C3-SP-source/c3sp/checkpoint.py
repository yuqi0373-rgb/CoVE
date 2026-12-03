from pathlib import Path
import torch

from .model import C3SP


def load_model(path, dataset, device='cpu'):
    payload = torch.load(Path(path), map_location='cpu', weights_only=True)
    state = payload
    for key in ('model', 'state_dict'):
        if isinstance(payload, dict) and key in payload and isinstance(payload[key], dict):
            state = payload[key]
            break
    if not isinstance(state, dict) or not state or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError('Checkpoint must contain a tensor state dictionary')
    if all(k.startswith('module.') for k in state):
        state = {k[7:]: v for k, v in state.items()}
    model = C3SP(dataset)
    prefixes = ('SC.t_s.base.mlp.', 'SC.t_l.base.mlp.', 'SC.t_t.mlp.')
    filtered = {k: v for k, v in state.items() if not k.startswith(prefixes)}
    if dataset in ('flower', 'stanford_car'):
        filtered = {k: v for k, v in filtered.items() if not k.startswith('SC.g_st.')}
    model.load_state_dict(filtered, strict=True)
    if isinstance(payload, dict) and 'backbone_counters' in payload:
        restore_counters(model, payload['backbone_counters'])
    return model.to(device)


def counters(model):
    return {name: m.num_batches_tracked for name, m in model.named_modules()
            if hasattr(m, 'num_batches_tracked') and isinstance(m.num_batches_tracked, int)}


def restore_counters(model, values):
    modules = dict(model.named_modules())
    for name, value in values.items():
        if name not in modules and 'feature_extractor.'+name in modules:
            name = 'feature_extractor.'+name
        if name not in modules or not isinstance(value, int) or value < 0:
            raise ValueError('Invalid backbone counter state')
        modules[name].num_batches_tracked = value


def save_weights(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    temporary = path.with_suffix(path.suffix+'.tmp')
    torch.save(state, temporary)
    temporary.replace(path)
