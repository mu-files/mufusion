"""The caller's ndarrays that mu keeps read-only while an Array can read them.

An Array reads the ndarray it was made from where it is, at realize, so a
write to that ndarray before then would change the result. ``lock_buffer``
makes the ndarray, and every ndarray along its ``.base``, read-only, and
returns a ``BufferLock``. Each Array that can read the ndarray holds the
lock in its ``_locks``, and an Array built from another Array's node holds
that Array through the node. When no Array holds a lock any more, mu makes
writable again each ndarray that the lock made read-only and that no other
lock still holds. An ndarray that was read-only before mu locked it stays
read-only.
"""

from __future__ import annotations

import threading
import weakref
from typing import Optional

import numpy as np

from ._meta import _base_chain


class BufferLock:
    """Keeps ndarrays read-only for as long as an Array holds it."""

    __slots__ = ("__weakref__",)


# Each ndarray that a live lock holds read-only, by its id: the ndarray and
# the number of live locks that hold it. The entry keeps the ndarray alive,
# so its id is not reused while the entry exists.
_held: dict[int, list] = {}

# The ndarrays no lock holds any more that could not be made writable yet,
# because a lock still holds their base read-only. Each is tried again
# when a lock is released.
_unlock_later: list[np.ndarray] = []

# The ids of the ndarrays of each lock that has been released and is not yet
# taken out of ``_held``. A lock released while ``_held`` is being changed,
# as when garbage collection frees an Array in the middle of
# ``lock_buffer``, waits here until that change ends.
_waiting: list[tuple[int, ...]] = []

_registry = threading.RLock()
_changing = False


def lock_buffer(arr: np.ndarray) -> Optional[BufferLock]:
    """Make ``arr`` and every ndarray along its ``.base`` read-only until the
    returned lock is gone. ``None`` where mu holds none of them: each was
    read-only already, and not by a lock of mu's."""
    global _changing
    ids: list[int] = []
    with _registry:
        _changing = True
        try:
            for current in _base_chain(arr):
                entry = _held.get(id(current))
                if entry is None:
                    if not current.flags.writeable:
                        continue
                    current.setflags(write=False)
                    entry = _held[id(current)] = [current, 0]
                entry[1] += 1
                ids.append(id(current))
        finally:
            _changing = False
    _release_waiting()
    if not ids:
        return None
    lock = BufferLock()
    finalizer = weakref.finalize(lock, _release, tuple(ids))
    finalizer.atexit = False
    return lock


def _release(ids: tuple[int, ...]) -> None:
    """Release a lock that held the ndarrays of ``ids``."""
    _waiting.append(ids)
    _release_waiting()


def _release_waiting() -> None:
    """Take each released lock out of ``_held``, unless ``_held`` is being
    changed, in which case the call that changes it does this when it ends."""
    global _changing
    with _registry:
        if _changing:
            return
        _changing = True
        try:
            while _waiting:
                _unlock(_waiting.pop())
        finally:
            _changing = False


def _unlock(ids: tuple[int, ...]) -> None:
    """Count one lock fewer on each ndarray of ``ids``, and make writable
    each that no lock holds any more."""
    freed = []
    for key in ids:
        entry = _held[key]
        entry[1] -= 1
        if entry[1] == 0:
            del _held[key]
            freed.append(entry[0])
    # ``ids`` runs from an ndarray to its base, and a view can be made
    # writable only once its base is, so the bases come first.
    pending = freed[::-1] + _unlock_later
    _unlock_later.clear()
    for array in pending:
        try:
            array.setflags(write=True)
        except ValueError:
            # A base is read-only. If a lock holds it, the array is tried
            # again when that lock goes; otherwise the base was read-only
            # before mu locked it, and the array stays read-only too.
            if any(id(base) in _held for base in _base_chain(array)[1:]):
                _unlock_later.append(array)
