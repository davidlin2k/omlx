# SPDX-License-Identifier: Apache-2.0
"""Keep files that are read once out of the file cache."""

import ctypes
import mmap

import numpy as np

_MS_INVALIDATE = 2


def drop_cached(fd: int) -> None:
    """Drop a file's pages from the file cache, after writing back unsaved ones."""
    libc = ctypes.CDLL(None)
    libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    with mmap.mmap(fd, 0, access=mmap.ACCESS_READ) as view:
        pages = np.frombuffer(view, dtype=np.uint8)
        libc.msync(pages.ctypes.data, len(pages), _MS_INVALIDATE)
        del pages
