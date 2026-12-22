

from importlib import import_module

from .runner import add_commands as _add_runner


def add_commands(sub) -> None:
    _add_runner(sub)
    for name in _OPTIONAL:
        try:
            mod = import_module(f".{name}", __name__)
        except ModuleNotFoundError as exc:
            if exc.name != f"{__name__}.{name}":  # a real missing dependency inside the module: do not hide it
                raise
            continue
        mod.add_commands(sub)
