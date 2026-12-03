import math
import torch
from torch import nn
from torch.nn import functional as F


class SpatialCurveField(nn.Module):
    def __init__(self):
        super().__init__()
        self.groups, self.width = 8, 8
        self.stem = nn.Conv2d(16, 64, 1, groups=8)
        self.norm = nn.GroupNorm(8, 64)
        self.near = nn.Conv2d(64, 64, 3, padding=1, groups=64)
        self.wide = nn.Conv2d(64, 64, 5, padding=2, groups=64)
        self.router = nn.Sequential(nn.Linear(12, 8), nn.SiLU(), nn.Linear(8, 2))
        self.head = nn.Conv2d(64, 24, 1, groups=8)
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, scale, condition):
        b, c, h, w = x.shape
        grouped = x.reshape(b, 8, c//8, h, w)
        mean, peak = grouped.mean(2), grouped.amax(2)
        inputs = torch.stack((torch.log1p(mean/scale), torch.log1p(peak/scale)), 2)
        z = F.silu(self.norm(self.stem(inputs.flatten(1, 2))))
        cond = condition.reshape(b, 8, c//8, 12).mean(2)
        route = self.router(cond).softmax(-1)
        near = self.near(z).reshape(b, 8, 8, h, w)
        wide = self.wide(z).reshape_as(near)
        mixed = near*route[..., 0, None, None, None] + wide*route[..., 1, None, None, None]
        field = .15*self.head(F.silu(mixed.flatten(1, 2))).tanh()
        return field.reshape(b, 8, 3, h, w).repeat_interleave(c//8, 1)


class CurveCalibration(nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = 1e-6
        self.controllers = nn.ModuleList(
            nn.Sequential(nn.Linear(12, 16), nn.SiLU(), nn.Linear(16, 3)) for _ in range(8))
        self.spatial = SpatialCurveField()
        self.readout_heads = nn.ModuleList(nn.Linear(16, 3) for _ in range(8))
        for controller in self.controllers:
            nn.init.zeros_(controller[-1].weight)
            nn.init.zeros_(controller[-1].bias)
        for head in self.readout_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def statistics(self, x, scale):
        with torch.no_grad():
            flat = x.detach().flatten(2)
            mean = flat.mean(-1)
            rms = flat.square().mean(-1).sqrt()
            peak = flat.amax(-1)
            probability = flat/flat.sum(-1, keepdim=True).clamp_min(self.eps)
            entropy = -(probability*probability.clamp_min(1e-12).log()).sum(-1)
            entropy = entropy/max(math.log(flat.shape[-1]), 1.)
            top = flat.topk(min(3, flat.shape[-1]), -1).values.mean(-1)/peak.clamp_min(self.eps)
            fraction = (flat>0).float().mean(-1)
            scalar = scale.flatten(1)
            local = torch.stack((torch.log1p(mean/scalar), torch.log1p(rms/scalar),
                                 torch.log1p(peak/scalar), entropy, top, fraction), -1)
            context = local.mean(1, keepdim=True).expand(-1, 640, -1)
            return torch.cat((local, context), -1)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            value = x.float()
            scale = value.square().mean((1, 2, 3), keepdim=True).clamp_min(self.eps**2).sqrt()
            condition = self.statistics(value, scale)
            outputs, hidden = [], []
            for controller, block in zip(self.controllers, condition.chunk(8, dim=1)):
                h = controller[1](controller[0](block))
                hidden.append(h)
                outputs.append(controller[2](h))
            logits = torch.cat(outputs, 1)
            a = torch.exp(math.log(2)*logits[..., 0].tanh())[..., None, None]
            b = torch.exp(math.log(2)*logits[..., 1].tanh())[..., None, None]
            gain = .25*torch.exp(math.log(2)*logits[..., 2].tanh())[..., None, None]
            field = self.spatial(value, scale, condition)
            a = a*field[:, :, 0].exp()
            b = b*field[:, :, 1].exp()
            gain = gain*field[:, :, 2].exp()
            u = value/scale
            result = gain*value.square()*((1+a*u)/(1+b*u))
            controls = torch.cat([head(h) for head, h in zip(self.readout_heads, hidden)], 1)
        return result.to(x.dtype), controls


class ConsensusPeakPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.original_pool = nn.AdaptiveMaxPool2d(1)
        self.context_projection = nn.Parameter(torch.empty(32, 640))
        nn.init.normal_(self.context_projection, std=1/math.sqrt(640))
        self.context_norm = nn.LayerNorm(32)
        self.context_readout = nn.Parameter(torch.zeros(640, 32))

    @staticmethod
    def neighbour_ids(peak_ids, h, w):
        yy, xx = peak_ids//w, peak_ids%w
        offsets = torch.tensor([(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)],
                               device=peak_ids.device)
        y, x = yy[..., None]+offsets[:, 0], xx[..., None]+offsets[:, 1]
        valid = (y>=0)&(y<h)&(x>=0)&(x<w)
        return y.clamp(0, h-1)*w+x.clamp(0, w-1), valid

    def forward(self, x, controls):
        pooled = self.original_pool(x)
        b, c, h, w = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            flat, peak = x.float().flatten(2), pooled.float().flatten(1)
            peak_ids = flat.argmax(-1)
            z = flat/peak.clamp_min(1e-6)[..., None]
            temperature = 1+3*controls[..., 0].sigmoid()
            local_mix = controls[..., 1].sigmoid()
            strength = .05*controls[..., 2].sigmoid()
            evidence = torch.where(z>0, z.clamp_min(1e-12).pow(temperature[..., None]), torch.zeros_like(z))
            global_mean = (evidence*z).sum(-1)/evidence.sum(-1).clamp_min(1e-12)
            ids, valid = self.neighbour_ids(peak_ids, h, w)
            local_evidence = evidence.gather(-1, ids)*valid
            local_mean = (local_evidence*z.gather(-1, ids)).sum(-1)/local_evidence.sum(-1).clamp_min(1e-12)
            consensus = local_mix*local_mean+(1-local_mix)*global_mean
            anchor = peak*(1-strength*(1-consensus))
            centered = evidence-evidence.mean(-1, keepdim=True)
            weight = self.context_projection.float()
            compressed = F.conv1d(centered, weight[..., None])
            at_peak = compressed.gather(-1, peak_ids[:, None].expand(-1, 32, -1)).transpose(1, 2)
            self_component = centered.gather(-1, peak_ids[..., None])
            context = at_peak-self_component*weight.T[None]
            context = F.layer_norm(context, (32,), self.context_norm.weight.float(),
                                   self.context_norm.bias.float(), self.context_norm.eps)
            direction = (context*self.context_readout.float()[None]).sum(-1)/math.sqrt(32)
            result = anchor*(1+.05*direction.tanh())
        return result.to(x.dtype)[..., None, None]
