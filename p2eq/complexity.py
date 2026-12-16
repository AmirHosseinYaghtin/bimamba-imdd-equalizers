"""Parameters and real multiplications per recovered symbol (Freire et al. 2021 convention).

Counted with forward hooks on a dummy input of L symbols:
    Conv1d : (C_in / groups) * k * C_out per output position (BatchNorm assumed folded: 0)
    Linear : in * out per row
    Mamba  : + scan_mults_per_token() per token (the scan has no Linear/Conv module)
    LSTM   : per time step, layer and direction 4H(I + H) (gates) + 3H (cell update products)
Activations, norms and additions are not counted (a common simplification; stated in
the paper). Per recovered symbol = total / (L * C_out).
"""
import torch
import torch.nn as nn


@torch.no_grad()
def count(model, in_channels, out_channels, L=1024):
    total = [0]
    hooks = []

    def conv_hook(m, inp, out):
        total[0] += (m.in_channels // m.groups) * m.kernel_size[0] * m.out_channels * out.shape[-1] * out.shape[0]

    def lin_hook(m, inp, out):
        total[0] += m.in_features * m.out_features * out[..., 0].numel()

    def mamba_hook(m, inp, out):
        total[0] += m.scan_mults_per_token() * inp[0].shape[0] * inp[0].shape[1]

    def lstm_hook(m, inp, out):
        steps = inp[0].shape[0] * inp[0].shape[1] if m.batch_first else inp[0].shape[0] * inp[0].shape[1]
        dirs, H = (2 if m.bidirectional else 1), m.hidden_size
        per_step = 0
        for layer in range(m.num_layers):
            I = m.input_size if layer == 0 else H * dirs
            per_step += dirs * (4 * H * (I + H) + 3 * H)
        total[0] += per_step * steps

    for mod in model.modules():
        if isinstance(mod, nn.LSTM):
            hooks.append(mod.register_forward_hook(lstm_hook))
        elif isinstance(mod, nn.Conv1d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lin_hook))
        elif hasattr(mod, "scan_mults_per_token"):
            hooks.append(mod.register_forward_hook(mamba_hook))
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    model(torch.zeros(1, in_channels, 2 * L, device=dev))
    model.train(was_training)
    for h in hooks:
        h.remove()
    params = sum(p.numel() for p in model.parameters())
    return {"params": params, "mults_per_symbol": total[0] / (L * out_channels),
            "mults_per_time_step": total[0] / L}
