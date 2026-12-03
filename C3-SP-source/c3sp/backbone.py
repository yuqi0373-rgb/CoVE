import torch
from torch import nn
from torch.nn import functional as F


class DropBlock(nn.Module):
    def __init__(self, block_size):
        super().__init__()
        self.block_size = block_size

    def forward(self, x, gamma):
        if not self.training:
            return x
        n, c, h, w = x.shape
        b = self.block_size
        mask = torch.distributions.Bernoulli(gamma).sample((n, c, h-b+1, w-b+1)).to(x.device)
        indices = mask.nonzero()
        offsets = torch.stack((torch.arange(b).view(-1, 1).expand(b, b).reshape(-1),
                               torch.arange(b).repeat(b)), dim=1).to(x.device)
        offsets = torch.cat((torch.zeros(b*b, 2, device=x.device).long(), offsets.long()), dim=1)
        padded = F.pad(mask, ((b-1)//2, b//2, (b-1)//2, b//2))
        if indices.shape[0]:
            expanded = indices.repeat(b*b, 1) + offsets.repeat(indices.shape[0], 1).view(-1, 4)
            padded[expanded[:, 0], expanded[:, 1], expanded[:, 2], expanded[:, 3]] = 1
        keep = 1-padded
        return keep*x*(keep.numel()/keep.sum().clamp_min(1))


class BasicBlock(nn.Module):
    def __init__(self, in_channels, channels, drop_block=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.LeakyReLU(.1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        self.maxpool = nn.MaxPool2d(2)
        self.downsample = nn.Sequential(nn.Conv2d(in_channels, channels, 1, bias=False),
                                        nn.BatchNorm2d(channels))
        self.drop_rate = .1
        self.num_batches_tracked = 0
        self.drop_block = drop_block
        self.block_size = 5 if drop_block else 1
        self.DropBlock = DropBlock(self.block_size)

    def forward(self, x):
        self.num_batches_tracked += 1
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        residual = self.downsample(residual)
        out += residual
        out = self.maxpool(self.relu(out))
        if self.drop_block:
            size = out.size(2)
            keep_rate = max(1-self.drop_rate/40000*self.num_batches_tracked, 1-self.drop_rate)
            gamma = (1-keep_rate)/self.block_size**2*size**2/(size-self.block_size+1)**2
            out = self.DropBlock(out, gamma)
        else:
            out = F.dropout(out, p=self.drop_rate, training=self.training, inplace=True)
        return out


class ResNet12(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(BasicBlock(3, 64))
        self.layer2 = nn.Sequential(BasicBlock(64, 160))
        self.layer3 = nn.Sequential(BasicBlock(160, 320, drop_block=True))
        self.layer4 = nn.Sequential(BasicBlock(320, 640, drop_block=True))

    def forward(self, x):
        x = self.layer1(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return f2, f3, f4
