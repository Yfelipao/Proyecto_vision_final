# =============================================================================
# src/models/msresnet.py
# Replicación exacta de la arquitectura MSResNet de:
#   Nah et al., "Deep Multi-Scale Convolutional Neural Network for
#   Dynamic Scene Deblurring", CVPR 2017.
#   https://github.com/SeungjunNah/DeepDeblur-PyTorch
# =============================================================================

import torch
import torch.nn as nn


def default_conv(in_channels, out_channels, kernel_size, bias=True):
    return nn.Conv2d(in_channels, out_channels, kernel_size,
                     padding=(kernel_size // 2), bias=bias)


class ResBlock(nn.Module):
    def __init__(self, n_feats, kernel_size, bias=True,
                 conv=default_conv, norm=False, act=nn.ReLU):
        super().__init__()
        modules = []
        for i in range(2):
            modules.append(conv(n_feats, n_feats, kernel_size, bias=bias))
            if norm:
                modules.append(nn.BatchNorm2d(n_feats))
            if act and i == 0:
                modules.append(act(inplace=True))
        self.body = nn.Sequential(*modules)

    def forward(self, x):
        return self.body(x) + x


class ResNet(nn.Module):
    def __init__(self, args, in_channels=3, out_channels=3,
                 n_feats=None, kernel_size=None, n_resblocks=None, mean_shift=True):
        super().__init__()
        self.n_feats     = args['n_feats']     if n_feats     is None else n_feats
        self.kernel_size = args['kernel_size'] if kernel_size is None else kernel_size
        self.n_resblocks = args['n_resblocks'] if n_resblocks is None else n_resblocks
        self.mean_shift  = mean_shift
        self.mean        = args['rgb_range'] / 2

        modules = [default_conv(in_channels, self.n_feats, self.kernel_size)]
        for _ in range(self.n_resblocks):
            modules.append(ResBlock(self.n_feats, self.kernel_size))
        modules.append(default_conv(self.n_feats, out_channels, self.kernel_size))
        self.body = nn.Sequential(*modules)

    def forward(self, x):
        if self.mean_shift:
            x = x - self.mean
        out = self.body(x)
        if self.mean_shift:
            out = out + self.mean
        return out


class conv_end(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, kernel_size=5, ratio=2):
        super().__init__()
        self.uppath = nn.Sequential(
            default_conv(in_channels, out_channels * ratio ** 2, kernel_size),
            nn.PixelShuffle(ratio)
        )

    def forward(self, x):
        return self.uppath(x)


class MSResNet(nn.Module):
    """Red multiescala de deblurring.

    La pirámide de entrada/salida está ordenada de mayor a menor resolución:
        input_pyramid[0]  / output_pyramid[0]  → resolución completa
        input_pyramid[-1] / output_pyramid[-1] → resolución más baja
    """

    def __init__(self, args):
        super().__init__()
        self.rgb_range = args['rgb_range']
        self.mean      = args['rgb_range'] / 2
        self.n_scales  = args['n_scales']

        self.body_models = nn.ModuleList([
            ResNet(args, in_channels=3, out_channels=3, mean_shift=False)
        ])
        for _ in range(1, self.n_scales):
            self.body_models.insert(
                0, ResNet(args, in_channels=6, out_channels=3, mean_shift=False)
            )

        self.conv_end_models = nn.ModuleList([None])
        for _ in range(1, self.n_scales):
            self.conv_end_models.append(
                conv_end(in_channels=3, out_channels=3)
            )

    def forward(self, input_pyramid):
        scales = range(self.n_scales - 1, -1, -1)

        for s in scales:
            input_pyramid[s] = input_pyramid[s] - self.mean

        output_pyramid = [None] * self.n_scales
        input_s = input_pyramid[-1]

        for s in scales:
            output_pyramid[s] = self.body_models[s](input_s)
            if s > 0:
                up_feat = self.conv_end_models[s](output_pyramid[s])
                input_s = torch.cat((input_pyramid[s - 1], up_feat), dim=1)

        for s in scales:
            output_pyramid[s] = output_pyramid[s] + self.mean

        return output_pyramid


def load_pretrained(model, path, device):
    """Carga pesos desde un .pt que puede ser state_dict directo o dict con clave 'G'."""
    state = torch.load(path, map_location=device, weights_only=False)
    state_dict = state['G'] if 'G' in state else state
    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    print(f'  Pesos cargados desde: {path}')
    return model
