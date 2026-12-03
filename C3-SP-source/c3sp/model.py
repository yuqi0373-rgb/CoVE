import math
import torch
from torch import nn
from torch.nn import functional as F

from .backbone import ResNet12
from .modules import CurveCalibration, ConsensusPeakPool


BASE_CLASSES = {'cub_raw': 100, 'flower': 51, 'stanford_car': 130, 'stanford_dog': 70}


def normalize(x):
    return x/(x.square().sum(-1, keepdim=True)+1e-12).sqrt()


def cosine_scores(vectors, way, shot):
    count = way*shot
    if way < 2 or shot < 1 or len(vectors[0]) <= count:
        raise ValueError('An episode requires at least two classes, support images and query images')
    scores = []
    for vector in vectors:
        support = vector[:count].reshape(way, shot, 640).mean(1)
        scores.append(F.linear(normalize(vector[count:]), normalize(support)))
    return scores[1], scores[2], scores[0]


class BasicConv(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 640, 1, bias=False)
        self.bn = nn.BatchNorm2d(640, eps=1e-5, momentum=.01)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class SelfEnhancement(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layer1 = nn.Sequential(nn.Conv2d(channels, channels, 1),
                                    nn.BatchNorm2d(channels), nn.ELU(inplace=True))
        self.layer2 = nn.Sequential(nn.Conv2d(channels, channels, 1),
                                    nn.BatchNorm2d(channels), nn.ELU(inplace=True))

    def forward(self, x):
        return self.layer2(self.layer1(x))


class ProjectionPool(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.max = nn.AdaptiveMaxPool2d(1)
        self.conv_block = nn.Sequential(BasicConv(channels))

    def forward(self, x):
        return self.max(self.conv_block(x)).flatten(1)


class CalibratedTransform(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.base.max = ConsensusPeakPool()
        self.interaction = CurveCalibration()

    def forward(self, x):
        y, controls = self.interaction(self.base.conv_block(x))
        return self.base.max(y, controls).flatten(1)


def gate(channels):
    return nn.Sequential(nn.Conv2d(channels, 16, 1), nn.BatchNorm2d(16),
                         nn.ReLU(inplace=True), nn.Conv2d(16, 1, 1))


class SC(nn.Module):
    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset
        self.self_t = SelfEnhancement(160)
        self.self_s = SelfEnhancement(320)
        self.self_l = SelfEnhancement(640)
        self.g_ls = gate(640)
        self.g_lt = gate(640)
        if dataset in ('cub_raw', 'stanford_dog'):
            self.g_st = gate(320)
        self.t_s = ProjectionPool(320)
        self.t_t = ProjectionPool(160)
        self.t_l = ProjectionPool(640)

    def forward(self, f_t, f_s, f_l):
        u_ls = F.interpolate(f_l, size=f_s.shape[-2:], mode='bilinear', align_corners=False)
        f_s1 = f_s*torch.sigmoid(self.g_ls(u_ls))+self.self_s(f_s)
        u_lt = F.interpolate(f_l, size=f_t.shape[-2:], mode='bilinear', align_corners=False)
        if self.dataset in ('cub_raw', 'stanford_dog'):
            u_st = F.interpolate(f_s, size=f_t.shape[-2:], mode='bilinear', align_corners=False)
            f_t1 = f_t*torch.sigmoid(self.g_lt(u_lt))+f_t*torch.sigmoid(self.g_st(u_st))+self.self_t(f_t)
        else:
            f_t1 = f_t*torch.sigmoid(self.g_lt(u_lt))+self.self_t(f_t)
        f_l1 = self.self_l(f_l)
        f_s = self.t_s(f_s1)
        f_t = self.t_t(f_t1)
        f_l = self.t_l(f_l1)
        return f_t, f_s, f_l


class VectorTransform(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.BatchNorm1d(640), nn.Linear(640, 640), nn.ELU(inplace=True))

    def forward(self, x):
        return .3*x+.7*self.mlp(x)


class C3SP(nn.Module):
    def __init__(self, dataset):
        super().__init__()
        if dataset not in BASE_CLASSES:
            raise ValueError(f'Unknown dataset: {dataset}')
        self.dataset = dataset
        self.feature_extractor = ResNet12()
        self.fc_t = VectorTransform()
        self.fc_s = VectorTransform()
        self.fc_l = VectorTransform()
        self.class_representative = nn.Linear(640, BASE_CLASSES[dataset], bias=False)
        self.SC = SC(dataset)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                n = module.kernel_size[0]*module.kernel_size[1]*module.out_channels
                nn.init.normal_(module.weight, 0, math.sqrt(2/n))
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261110)
            self.SC.t_s = CalibratedTransform(self.SC.t_s)
            torch.manual_seed(20261111)
            self.SC.t_l = CalibratedTransform(self.SC.t_l)

    def encode(self, images):
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, 84, 84):
            raise ValueError('Expected RGB image tensors [N,3,84,84]')
        ft, fs, fl = self.SC(*self.feature_extractor(images))
        return self.fc_t(ft), self.fc_s(fs), self.fc_l(fl)

    def forward(self, images, way=10, shot=5):
        vectors = self.encode(images)
        parts = cosine_scores(vectors, way, shot)
        global_scores = F.linear(F.normalize(vectors[2], p=2, dim=-1),
                                 F.normalize(self.class_representative.weight, p=2, dim=-1))
        return *parts, global_scores
