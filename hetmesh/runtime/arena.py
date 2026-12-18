"""Persistent byte arenas shared across execution steps."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from ..contract.capability import _integer, _name


@dataclass(frozen=True)
class ArenaSlice:
    name: str
    byte_offset: int
    byte_length: int
    aligned_bytes: int


@dataclass(frozen=True)
class ArenaLayout:
    alignment: int
    total_bytes: int
    slices_by_name: Mapping[str, ArenaSlice]

    def __post_init__(self):
        _integer(self.alignment, "alignment", 1)
        if self.alignment & (self.alignment - 1):
            raise ValueError("alignment must be a power of two")
        offset = 0
        for name, part in self.slices_by_name.items():
            _name(name, "entry name")
            _integer(part.byte_length, "byte_length", 1)
            padded = -(-part.byte_length // self.alignment) * self.alignment
            if (part.name, part.byte_offset, part.aligned_bytes) != (name, offset, padded):
                raise ValueError("invalid arena slice")
            offset += padded
        if offset != self.total_bytes:
            raise ValueError("inconsistent arena size")
        object.__setattr__(self, "slices_by_name", MappingProxyType(dict(self.slices_by_name)))


def pack_arena(entries: Sequence[tuple[str, int]], *, alignment: int = 4096) -> ArenaLayout:
    _integer(alignment, "alignment", 1)
    parts = {}
    offset = 0
    for name, size in entries:
        _name(name, "entry name")
        _integer(size, "byte length", 1)
        if name in parts:
            raise ValueError(f"duplicate arena entry {name}")
        padded = -(-size // alignment) * alignment
        parts[name] = ArenaSlice(name, offset, size, padded)
        offset += padded
    return ArenaLayout(alignment, offset, parts)


class ResidentArena:
    """Align offsets relative to the caller-owned allocation; never copy or resize it."""

    def __init__(self, layout: ArenaLayout, buffer):
        if isinstance(buffer, np.ndarray):
            if buffer.dtype != np.uint8 or not buffer.flags.c_contiguous or not buffer.flags.writeable:
                raise ValueError("expected writable contiguous uint8 storage")
        elif str(getattr(buffer, "dtype", None)) != "torch.uint8" or not buffer.is_contiguous():
            raise ValueError("expected contiguous uint8 storage")
        flat = buffer.reshape(-1) if isinstance(buffer, np.ndarray) else buffer.view(-1)
        if len(flat) < layout.total_bytes:
            raise ValueError("buffer is too small for the arena")
        self.layout = layout
        self.buffer = buffer
        self._views = {
            name: flat[s.byte_offset : s.byte_offset + s.byte_length] for name, s in layout.slices_by_name.items()
        }

    def view(self, name: str):
        return self._views[name]
