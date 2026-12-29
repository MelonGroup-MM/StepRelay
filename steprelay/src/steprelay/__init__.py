"""Training-free scheduling for causal video denoisers."""

from .cache import KVCache
from .callbacks import CallbackAdapter, StepContext, bind_step
from .devices import device_plan
from .pipeline import Adapter, Pipeline, Prediction, accelerate
from .schedule import StepRelay

__version__ = "1.0.0"


def generate(model, **kwargs):
    """Run the local, single-node launcher and return the result directory."""
    from .cli import generate as run

    return run(model, **kwargs)


__all__ = [
    "CallbackAdapter",
    "bind_step",
    "KVCache",
    "StepContext",
    "device_plan",
    "generate",
    "StepRelay",
    "Adapter",
    "Prediction",
    "Pipeline",
    "accelerate",
]
