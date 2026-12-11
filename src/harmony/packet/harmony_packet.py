from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, ClassVar, Self

import h5py
import numpy as np


def array_field(*shape: str | int, optional: bool = False) -> Any:
    """
    Dataclass field for an array with the given shape. Each entry of `shape`
    is either a fixed size, or the name of a dimension which must have the same
    size in every field of the packet that uses it. Optional fields default to None.
    """
    if optional:
        return field(default=None, metadata={"shape": shape})
    return field(metadata={"shape": shape})


@dataclass(frozen=True, eq=False, kw_only=True)
class Packet:
    """
    Base class for the information passed between steps. Subclasses are frozen,
    keyword only, dataclasses; fields made with `array_field` are converted to
    numpy arrays and have their shapes checked on construction.
    """

    packet_key: ClassVar[str]  # name by which steps ask for this packet in `run`

    def __post_init__(self):
        dims = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if "shape" not in f.metadata or value is None:
                continue
            value = np.asarray(value)
            object.__setattr__(self, f.name, value)
            shape = f.metadata["shape"]
            if value.ndim != len(shape) or any(
                size != (dim if isinstance(dim, int) else dims.setdefault(dim, size))
                for dim, size in zip(shape, value.shape)
            ):
                expected = ", ".join(
                    f"{dim}={dims[dim]}" if dim in dims else str(dim) for dim in shape
                )
                raise ValueError(
                    f"{type(self).__name__}.{f.name} has shape {value.shape}, expected ({expected})"
                )

    def save(self, filepath: Path):
        """Save to an HDF5 file with one dataset per field, fields which are None are left out."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        tmp = filepath.with_name(filepath.name + ".tmp")  # a killed job never leaves half a result
        with h5py.File(tmp, "w") as h5:
            h5.attrs["packet_key"] = self.packet_key
            for f in fields(self):
                value = getattr(self, f.name)
                if isinstance(value, dict):
                    h5.create_group(f.name).attrs.update(value)
                elif value is not None:
                    h5.create_dataset(f.name, data=value)
        tmp.replace(filepath)

    @classmethod
    def load(cls, filepath: Path) -> Self:
        is_array = {f.name: "shape" in f.metadata for f in fields(cls)}
        kwargs = {}
        with h5py.File(filepath, "r") as h5:
            if h5.attrs.get("packet_key") != cls.packet_key:
                raise ValueError(
                    f"{filepath} holds a {h5.attrs.get('packet_key')!r}, not a {cls.packet_key!r}"
                )
            for name, item in h5.items():
                if isinstance(item, h5py.Group):
                    kwargs[name] = {
                        k: v.item() if hasattr(v, "item") else v for k, v in item.attrs.items()
                    }
                else:
                    value = item[()]
                    if isinstance(value, bytes):  # h5py reads a str back as bytes
                        value = value.decode()
                    elif not is_array.get(name, True):
                        value = value.item()
                    kwargs[name] = value
        unknown = sorted(set(kwargs) - is_array.keys())
        if unknown:
            raise ValueError(
                f"{filepath} has fields {unknown} which a {cls.__name__} does not have, "
                "load it with the packet class it was saved from"
            )
        return cls(**kwargs)
