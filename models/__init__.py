"""Model registry. Each entry is imported only when chosen, so a missing member file fails only for its own name.

Contract: Cls(n_features, t_in, t_out, n_targets, **hparams), forward(x [B, t_in, n_features]) -> [B, t_out, n_targets],
all in scaled units.
"""
import importlib

REGISTRY = {
    "linear": "models.linear:Linear",
    "mlp": "models.mlp:MLP",
    "cnn": "models.cnn:CNN1D",
    "lstm": "models.lstm:LSTM",
    "gru": "models.gru:GRU",
    "transformer": "models.transformer:Transformer",
}


def build(name, n_features, t_in, t_out, n_targets, **hparams):
    if name not in REGISTRY:
        raise ValueError(f"unknown model {name!r}; choose one of {sorted(REGISTRY)}")
    module_name, class_name = REGISTRY[name].split(":")
    file = module_name.replace(".", "/") + ".py"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        if e.name != module_name:
            raise
        raise ModuleNotFoundError(f"model {name!r} needs {file}; create it with class {class_name}") from None
    if not hasattr(module, class_name):
        raise AttributeError(f"{file} has no class {class_name}, which model {name!r} needs")
    return getattr(module, class_name)(n_features, t_in, t_out, n_targets, **hparams)
