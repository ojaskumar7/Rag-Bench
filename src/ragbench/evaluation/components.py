"""Load components from trusted experiment configuration."""

from importlib import import_module
from typing import TypeVar

from ragbench.core.exceptions import ConfigError

Component = TypeVar("Component")


def load_component(
    module: str, class_name: str, expected: type[Component], label: str
) -> Component:
    identity = f"{module}.{class_name}"
    try:
        component = getattr(import_module(module), class_name)
        if not isinstance(component, type) or not issubclass(component, expected):
            raise TypeError(f"{label} class must inherit {expected.__name__}")
        return component()
    except Exception as error:
        raise ConfigError(
            f"could not initialize {label} {identity!r}: {type(error).__name__}: {error}"
        ) from error
