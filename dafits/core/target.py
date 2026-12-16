"""An array-like that writes what is assigned to it into a FITS image."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from dafits.core.location import DataLocation
from dafits.core.regions import Index, write_region


@dataclass(frozen=True)
class FitsTarget:
    """Writes assignments into a FITS image's data in place.

    Use it as the target of `dask.array.store` with `lock=False`: it carries
    only a `DataLocation`, so it pickles to any worker that can open the file,
    and each block is written by the task that made it.
    """

    location: DataLocation
    """Where the data lie"""

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the data."""
        return self.location.shape

    @property
    def dtype(self) -> np.dtype[Any]:
        """Dtype of the values."""
        return np.dtype(self.location.dtype)

    @property
    def ndim(self) -> int:
        """Number of axes."""
        return self.location.ndim

    def __setitem__(self, index: Index, value: ArrayLike) -> None:
        """Write `value` into the region `index` selects."""
        values = np.asarray(value)
        region = (
            np.empty(self.shape, dtype=bool)[index].shape if values.ndim == 0 else None
        )
        write_region(
            self.location, index, values if region is None else np.full(region, values)
        )
