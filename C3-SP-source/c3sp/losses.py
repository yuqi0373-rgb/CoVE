import torch
from torch.nn import functional as F


def intra_inter_loss(scores, target, scale, intra, inter):
    positive = scores.gather(1, target[:, None]).squeeze(1)
    mask = F.one_hot(target, scores.shape[1]).bool()
    negative = (scale*(scores-(intra-inter))).masked_fill(mask, -torch.inf)
    return (F.softplus(scale*(intra-positive))+F.softplus(torch.logsumexp(negative, dim=1))).mean()


def training_loss(outputs, query_target, global_target, scale, intra, inter):
    return sum(intra_inter_loss(s, query_target, scale, intra, inter) for s in outputs[:3])+intra_inter_loss(outputs[3], global_target, scale, intra, inter)
