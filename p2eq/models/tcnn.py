"""TCNN equalizer: the Phase 1 model (tcnn-githublinked.ipynb, cells 9-10), with the input
and output channel counts made arguments so the same code serves 1->1 and 6->6.

Unchanged from Phase 1: residual blocks of dilated convolutions (kernel 3, symmetric
'same' padding, i.e. non-causal), BatchNorm after every conv, LeakyReLU(0.1), no dropout,
first block without skip, no global input residual, stride-2 head (2 samples/symbol in,
1 estimate/symbol out). Phase 1 configuration: 3 blocks, dilations 1..256, 64 channels,
receptive field 3067 samples = 1534 symbols, 324,993 parameters.
"""
import torch.nn as nn

PHASE1_DILATIONS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 dilations=PHASE1_DILATIONS, skip_connection=True):
        super().__init__()
        assert kernel_size % 2 == 1, "Kernel size should be odd for symmetric padding"

        def conv_block(in_c, out_c, dilation):
            return nn.Sequential(
                nn.Conv1d(in_c, out_c, kernel_size, dilation=dilation,
                          padding=dilation * (kernel_size - 1) // 2),
                nn.BatchNorm1d(out_c),
                nn.LeakyReLU(0.1),
            )

        ch = [in_channels] + [out_channels] * len(dilations)
        self.convs = nn.Sequential(*[conv_block(ch[i], ch[i + 1], d) for i, d in enumerate(dilations)])
        self.projection = (nn.Conv1d(in_channels, out_channels, kernel_size=1)
                           if (in_channels != out_channels and skip_connection) else None)
        self.skip_connection = skip_connection
        self.activation = nn.LeakyReLU(0.1)

    def forward(self, x):
        out = self.convs(x)
        if self.skip_connection:
            out = out + (self.projection(x) if self.projection is not None else x)
        return self.activation(out)


class TCNN(nn.Module):
    """x: [B, in_channels, 2L] (2 samples/symbol) -> [B, out_channels, L]."""

    def __init__(self, in_channels=1, out_channels=1, num_blocks=3, channels=64,
                 kernel_size=3, dilations=PHASE1_DILATIONS):
        super().__init__()
        layers = [ResidualBlock(in_channels, channels, kernel_size, dilations, skip_connection=False)]
        for _ in range(num_blocks - 1):
            layers.append(ResidualBlock(channels, channels, kernel_size, dilations, True))
        self.layers = nn.Sequential(*layers)
        self.head = nn.Conv1d(channels, out_channels, kernel_size=2, stride=2)
        self.receptive_field = 1 + num_blocks * sum((kernel_size - 1) * d for d in dilations)  # samples

    def forward(self, x):
        return self.head(self.layers(x))
