"""ImageNet ReActNet-18 (official resnet/birealnet.py layout) with the v5 HMV binary conv.

The model reuses birealnet_hmv.HardBinaryConv / BasicBlock unchanged (bit-exact tested on CIFAR)
and only swaps the stem for the official ImageNet one (7x7/2 conv, BN, 3x3/2 max-pool, 1000 classes).

Operator per binary conv, set with set_operator(model, op):
  exact  : scaling * conv(x, sign(w))                 = official ReActNet Step-2 forward
  popbin : scaling * sign(conv(x, sign(w)))  (0 -> -1) = birealnet_hmv flat path
  hmv    : scaling * HMV(x, sign(w))                   = birealnet_hmv HMV path (2 or 3 levels)
"""
import re
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from birealnet_hmv import BasicBlock, BiRealNet, HardBinaryConv

HMV_ONLY_KEYS = re.compile(r".*binary_conv\.(threshold_l1|threshold_l2|majority_voter\.alpha)$")


class ReActNet18ImageNet(BiRealNet):
    def __init__(self, hmv_config=None, num_classes=1000):
        super().__init__(BasicBlock, [4, 4, 4, 4], num_classes=num_classes, hmv_config=hmv_config)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        # BiRealNet.forward = fc(avgpool(layers(maxpool(bn1(conv1(x)))))) -- same order as official.


def _exact_forward(self, x):
    binary_weights, scaling = self._binary_weights()
    return scaling * F.conv2d(x, binary_weights, stride=self.stride, padding=self.padding)


def set_operator(model, op):
    if op not in ("exact", "popbin", "hmv"):
        raise ValueError(op)
    for _, module in model.binary_convs():
        module.hmv_enabled = op == "hmv"
        if op == "exact":
            module.forward = types.MethodType(_exact_forward, module)
        elif "forward" in module.__dict__:
            del module.forward


def parse_config(name):
    """'exact' | 'popbin' | '2L-G16' | '3L-G8' -> (op, hmv_config)."""
    if name in ("exact", "popbin"):
        return name, dict(hmv_group_size=64, hmv_wiring="channel", hmv_levels=2, hmv_chunk_size=64)
    m = re.fullmatch(r"([23])L-G(64|32|16|8)", name)
    if not m:
        raise ValueError("config must be exact, popbin or <2|3>L-G<64|32|16|8>: " + name)
    levels, group = int(m.group(1)), int(m.group(2))
    if levels == 3 and group == 64:
        raise ValueError("3L needs G < 64")
    return "hmv", dict(hmv_group_size=group, hmv_wiring="channel", hmv_levels=levels, hmv_chunk_size=64)


def build(name):
    op, cfg = parse_config(name)
    model = ReActNet18ImageNet(hmv_config=cfg)
    set_operator(model, op)
    return model


def load_checkpoint_file(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_official(model, checkpoint):
    """Load an official ReActNet resnet checkpoint (DataParallel 'module.' keys allowed).
    Only the HMV-only parameters (T1, T2, alpha) may be missing; nothing may be unexpected."""
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    state = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in state.items()}
    result = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in result.missing_keys if not HMV_ONLY_KEYS.match(k)]
    if bad_missing or result.unexpected_keys:
        raise RuntimeError("checkpoint mismatch: missing={} unexpected={}".format(bad_missing[:8], result.unexpected_keys[:8]))
    zeros = sum(int((m.weight == 0).sum()) for _, m in model.binary_convs())
    return {"loaded": len(state), "hmv_defaults": len(result.missing_keys), "zero_binary_weights": zeros}
