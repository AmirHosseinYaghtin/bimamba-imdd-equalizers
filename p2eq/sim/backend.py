"""Array backend for the link simulator: the same simulator code runs on numpy (CPU,
float64, used by the tests and the numpy baselines) or on PyTorch (CPU or GPU, float32,
used during training). Only the handful of operations the simulator needs are wrapped."""
import numpy as np


def _int_seed(seed):
    """Any numpy-style seed (int or list of ints) -> one 63-bit int (for torch generators)."""
    return int(np.random.SeedSequence(seed).generate_state(2, np.uint64)[0] >> np.uint64(1))


class NumpyBackend:
    name = "numpy"

    def __init__(self, dtype="float64"):
        self.float = np.dtype(dtype)
        self.complex = np.result_type(self.float, np.complex64)
        self.pi = np.pi

    # creation / conversion
    def asarray(self, x, dtype=None):
        return np.asarray(x, dtype=self.float if dtype is None else dtype)

    def zeros(self, shape):
        return np.zeros(shape, dtype=self.float)

    def arange(self, n):
        return np.arange(n)

    def to_numpy(self, x):
        return np.asarray(x)

    # math
    fft = staticmethod(lambda x: np.fft.fft(x, axis=-1))
    ifft = staticmethod(lambda x: np.fft.ifft(x, axis=-1))
    exp, sin, cos = staticmethod(np.exp), staticmethod(np.sin), staticmethod(np.cos)
    sqrt, tanh, log = staticmethod(np.sqrt), staticmethod(np.tanh), staticmethod(np.log)
    abs, real = staticmethod(np.abs), staticmethod(np.real)

    def fftfreq(self, n, d):
        return np.fft.fftfreq(n, d)

    def clip(self, x, lo, hi):
        return np.clip(x, lo, hi)

    def mean(self, x, axis=-1, keepdims=True):
        return np.mean(x, axis=axis, keepdims=keepdims)

    def stack(self, xs, axis=0):
        return np.stack(xs, axis=axis)

    # randomness
    def rng(self, seed):
        return np.random.default_rng(seed)

    def randn(self, gen, shape):
        return gen.standard_normal(shape).astype(self.float, copy=False)

    def rand(self, gen, shape):
        return gen.random(shape).astype(self.float, copy=False)


class TorchBackend:
    name = "torch"

    def __init__(self, device="cpu", dtype="float32"):
        import torch
        self.t = torch
        self.device = torch.device(device)
        self.float = getattr(torch, dtype)
        self.complex = torch.complex64 if self.float == torch.float32 else torch.complex128
        self.pi = float(np.pi)

    def asarray(self, x, dtype=None):
        t = self.t
        if isinstance(x, t.Tensor):
            return x.to(self.device, self.float if dtype is None else dtype)
        return t.as_tensor(np.asarray(x), dtype=self.float if dtype is None else dtype, device=self.device)

    def zeros(self, shape):
        return self.t.zeros(shape, dtype=self.float, device=self.device)

    def arange(self, n):
        return self.t.arange(n, device=self.device)

    def to_numpy(self, x):
        return x.detach().cpu().numpy()

    def fft(self, x):
        return self.t.fft.fft(x, dim=-1)

    def ifft(self, x):
        return self.t.fft.ifft(x, dim=-1)

    def fftfreq(self, n, d):
        return self.t.fft.fftfreq(n, d, device=self.device, dtype=self.float)

    def __getattr__(self, name):                    # exp, sin, cos, sqrt, tanh, log, abs, real
        if name in ("exp", "sin", "cos", "sqrt", "tanh", "log", "abs", "real"):
            return getattr(self.t, name)
        raise AttributeError(name)

    def clip(self, x, lo, hi):
        return self.t.clamp(x, lo, hi)

    def mean(self, x, axis=-1, keepdims=True):
        return x.mean(dim=axis, keepdim=keepdims)

    def stack(self, xs, axis=0):
        return self.t.stack(xs, dim=axis)

    def rng(self, seed):
        g = self.t.Generator(device=self.device)
        g.manual_seed(_int_seed(seed))
        return g

    def randn(self, gen, shape):
        return self.t.randn(shape, generator=gen, device=self.device, dtype=self.float)

    def rand(self, gen, shape):
        return self.t.rand(shape, generator=gen, device=self.device, dtype=self.float)


def get_backend(name="numpy", device="cpu"):
    if name == "numpy":
        return NumpyBackend()
    if name == "torch":
        return TorchBackend(device)
    raise ValueError(name)
