"""PyTorch port of the DeepSORT MARS-small128 appearance network (Wojke & Bewley cosine-metric CNN).

Layer order, TF 'SAME' padding, BN epsilon 1e-3, ELU and NHWC flatten order follow the frozen graph
`mars-small128.pb`. Input: uint8 BGR crops 128x64 (H x W), exactly as the DeepSORT box encoder feeds them;
the graph itself reverses channels to RGB and uses raw 0-255 values. Output: L2-normalised 128-d feature.
`convert_pb` copies every constant from the graph; equivalence is checked by tests/check_mars_port.py (needs TensorFlow).
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


def same_pad(x, k, s):
    h, w = x.shape[-2:]
    ph = max((math.ceil(h / s) - 1) * s + k - h, 0)
    pw = max((math.ceil(w / s) - 1) * s + k - w, 0)
    return F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))


class Conv(nn.Module):
    """TF conv with SAME padding; optional bias."""
    def __init__(self, cin, cout, k, s=1, bias=False):
        super().__init__()
        self.k, self.s = k, s
        self.conv = nn.Conv2d(cin, cout, k, s, 0, bias=bias)

    def forward(self, x):
        return self.conv(same_pad(x, self.k, self.s))


class CBE(nn.Module):
    """conv (no bias) + BN + ELU."""
    def __init__(self, cin, cout, s=1):
        super().__init__()
        self.conv = Conv(cin, cout, 3, s)
        self.bn = nn.BatchNorm2d(cout, eps=1e-3)

    def forward(self, x):
        return F.elu(self.bn(self.conv(x)))


class Residual(nn.Module):
    """Pre-activation residual block. First block of the net has no pre-BN; down-sampling blocks project the raw input."""
    def __init__(self, cin, cout, first=False, dropout=0.0):
        super().__init__()
        self.first, self.down = first, cin != cout
        if not first:
            self.pre = nn.BatchNorm2d(cin, eps=1e-3)
        self.c1 = CBE(cin, cout, 2 if self.down else 1)
        self.drop = nn.Dropout(dropout)
        self.c2 = Conv(cout, cout, 3, 1, bias=True)
        if self.down:
            self.proj = Conv(cin, cout, 1, 2)

    def forward(self, x):
        y = x if self.first else F.elu(self.pre(x))
        y = self.c2(self.drop(self.c1(y)))
        return (self.proj(x) if self.down else x) + y


class MarsNet(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.conv1_1, self.conv1_2 = CBE(3, 32), CBE(32, 32)
        self.blocks = nn.ModuleList([Residual(32, 32, first=True, dropout=dropout), Residual(32, 32, dropout=dropout),
                                     Residual(32, 64, dropout=dropout), Residual(64, 64, dropout=dropout),
                                     Residual(64, 128, dropout=dropout), Residual(128, 128, dropout=dropout)])
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(16384, 128, bias=False)
        self.fc1_bn = nn.BatchNorm1d(128, eps=1e-3)
        self.ball_bn = nn.BatchNorm1d(128, eps=1e-3)

    def forward(self, bgr_uint8_nhwc):
        """bgr_uint8_nhwc: (N,128,64,3) uint8 or float 0-255, BGR. Returns (N,128) unit vectors."""
        x = bgr_uint8_nhwc.float().flip(-1).permute(0, 3, 1, 2)
        x = self.conv1_2(self.conv1_1(x))
        x = F.max_pool2d(x, 3, 2)  # TF VALID
        for b in self.blocks:
            x = b(x)
        x = x.permute(0, 2, 3, 1).flatten(1)  # TF NHWC flatten order
        x = F.elu(self.fc1_bn(self.fc1(self.drop(x))))
        x = self.ball_bn(x)
        return x / torch.sqrt(1e-8 + (x * x).sum(1, keepdim=True))


def convert_pb(pb_path):
    """Return a MarsNet state_dict built from the frozen graph constants (needs TensorFlow; run once locally)."""
    import tensorflow as tf
    from tensorflow.python.framework import tensor_util
    gd = tf.compat.v1.GraphDef(); gd.ParseFromString(open(pb_path, 'rb').read())
    c = {n.name: tensor_util.MakeNdarray(n.attr['value'].tensor) for n in gd.node if n.op == 'Const'}
    t = lambda a: torch.from_numpy(a.copy()).float()
    conv = lambda w: t(w.transpose(3, 2, 0, 1))
    sd = {}
    def bn(prefix, tf_prefix):
        sd[prefix + '.weight'] = t(c[tf_prefix + '/Const']); sd[prefix + '.bias'] = t(c[tf_prefix + '/beta'])
        sd[prefix + '.running_mean'] = t(c[tf_prefix + '/moving_mean']); sd[prefix + '.running_var'] = t(c[tf_prefix + '/moving_variance'])
        sd[prefix + '.num_batches_tracked'] = torch.tensor(0)
    for name in ['conv1_1', 'conv1_2']:
        sd[f'{name}.conv.conv.weight'] = conv(c[f'{name}/weights']); bn(f'{name}.bn', f'{name}/{name}/bn')
    tfb = ['conv2_1', 'conv2_3', 'conv3_1', 'conv3_3', 'conv4_1', 'conv4_3']
    for i, name in enumerate(tfb):
        p = f'blocks.{i}'
        if i:
            bn(f'{p}.pre', f'{name}/bn')
        sd[f'{p}.c1.conv.conv.weight'] = conv(c[f'{name}/1/weights']); bn(f'{p}.c1.bn', f'{name}/1/{name}/1/bn')
        sd[f'{p}.c2.conv.weight'] = conv(c[f'{name}/2/weights']); sd[f'{p}.c2.conv.bias'] = t(c[f'{name}/2/biases'])
        if f'{name}/projection/weights' in c:
            sd[f'{p}.proj.conv.weight'] = conv(c[f'{name}/projection/weights'])
    sd['fc1.weight'] = t(c['fc1/weights'].T); bn('fc1_bn', 'fc1/fc1/bn'); bn('ball_bn', 'ball')
    return sd
