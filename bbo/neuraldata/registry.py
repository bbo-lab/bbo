"""Opening data by its file name (MATLAB's Bobdata.fromPath)."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

from .errors import NotAvailableError


@dataclass(frozen=True)
class Format:
    name: str
    suffixes: tuple[str, ...]
    source: object  # A NeuralData class, or "module:Class" imported when first needed.
    install: str | None = None  # What to install if the module is missing.

    def accepts(self, path) -> bool:
        return Path(path).name.lower().endswith(self.suffixes)

    def load(self):
        if not isinstance(self.source, str):
            return self.source
        module, _, name = self.source.partition(":")
        try:
            return getattr(import_module(module), name)
        except ImportError as error:
            hint = f" (pip install {self.install})" if self.install else ""
            raise NotAvailableError(f"Reading {self.name} data needs {module}{hint}: {error}") from error


_FORMATS: list[Format] = []


def register_format(name: str, suffixes, source, *, install: str | None = None) -> None:
    """Let open_data open files whose names end in one of suffixes (case-insensitive) with source: a
    NeuralData class with a from_path classmethod, or "module:Class" to import when first used. A later
    registration of a suffix takes precedence."""
    suffixes = (suffixes,) if isinstance(suffixes, str) else tuple(suffixes)
    if not suffixes or any(not isinstance(suffix, str) or not suffix for suffix in suffixes):
        raise ValueError("A format needs file name suffixes.")
    _FORMATS.append(Format(name, tuple(suffix.lower() for suffix in suffixes), source, install))


def formats() -> list[Format]:
    """The registered formats, the preferred last."""
    return list(_FORMATS)


def open_data(path, **options):
    """Open a file as NeuralData, choosing the source by its name; options go to the source's from_path."""
    for item in reversed(_FORMATS):
        if item.accepts(path):
            return item.load().from_path(path, **options)
    known = ", ".join(f"{item.name} ({' '.join(item.suffixes)})" for item in _FORMATS)
    raise NotAvailableError(f"No source reads {Path(path).name}; formats: {known}.")


# Sources that live with their tools, imported only when such a file is opened.
register_format("bob2", (".bob2", ".bob2.yml"), "richard.neuraldata:RichardData", install="bbo-richard")
