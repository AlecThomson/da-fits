"""Naming the axes of an image from its FITS header."""

from __future__ import annotations

import re

from astropy.io import fits


def name_axes(header: fits.Header | None, ndim: int) -> tuple[str, ...]:
    """Name each numpy axis from its CTYPE, as dimension names.

    The projection is dropped and the rest lowercased, so "RA---SIN" becomes
    "ra" and "FREQ" becomes "freq". Axes without a CTYPE, or sharing a name,
    are named "axisN" after their FITS axis number.

    Args:
        header (fits.Header | None): Header of the image.
        ndim (int): Number of axes.

    Returns:
        tuple[str, ...]: A name per axis, in numpy order.
    """
    found = []
    for axis in range(ndim):
        ctype = str((header or {}).get(f"CTYPE{ndim - axis}", "")).strip()
        found.append(re.split(r"-{1,4}", ctype, maxsplit=1)[0].lower())
    return tuple(
        name if name and found.count(name) == 1 else f"axis{ndim - axis}"
        for axis, name in enumerate(found)
    )
