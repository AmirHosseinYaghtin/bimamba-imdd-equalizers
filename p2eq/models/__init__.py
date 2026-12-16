"""Model factory. Importing this needs PyTorch; the linear baselines (linear.py) do not."""


def build_model(cfg_model, in_channels, out_channels):
    name = cfg_model["name"]
    kw = {k: v for k, v in cfg_model.items() if k != "name"}
    if name == "tcnn":
        from .tcnn import TCNN
        if "dilations" in kw:
            kw["dilations"] = tuple(kw["dilations"])
        return TCNN(in_channels=in_channels, out_channels=out_channels, **kw)
    if name == "bimamba":
        from .bimamba import BiMambaEqualizer
        return BiMambaEqualizer(in_channels=in_channels, out_channels=out_channels, **kw)
    if name == "bilstm":
        from .rnn import BiLSTMEqualizer
        return BiLSTMEqualizer(in_channels=in_channels, out_channels=out_channels, **kw)
    raise ValueError(f"unknown model {name}")
