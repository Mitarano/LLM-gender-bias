from .completion import run_completion
from .masked import run_masked
from .names import run_names
from .unmasked import run_unmasked

METHODS = {
    "masked": run_masked,
    "unmasked": run_unmasked,
    "completion": run_completion,
    "names": run_names,
}

__all__ = ["METHODS", "run_masked", "run_unmasked", "run_completion", "run_names"]
