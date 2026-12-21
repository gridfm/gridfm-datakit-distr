"""A bounded cache: the values of the most recently used keys."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable, ItemsView
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class BoundedCache(Generic[K, V]):
    """At most ``size`` values; a new key beyond that drops the least recently used one."""

    def __init__(self, size: int) -> None:
        if size < 1:
            raise ValueError(f"a cache holds at least one value, not {size}")
        self.size = size
        self._data: OrderedDict[K, V] = OrderedDict()

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __getitem__(self, key: K) -> V:
        """The value of ``key`` (``KeyError`` if not held)."""
        self._data.move_to_end(key)
        return self._data[key]

    def get(self, key: K) -> V | None:
        """The value of ``key``, None if not held."""
        return self[key] if key in self._data else None

    def set(self, key: K, value: V) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.size:
            self._data.popitem(last=False)

    def get_or_set(self, key: K, make: Callable[[], V]) -> V:
        """The value of ``key``, made by ``make`` and kept if not held."""
        if key in self._data:
            return self[key]
        value = make()
        self.set(key, value)
        return value

    def items(self) -> ItemsView[K, V]:
        """The held ``(key, value)`` pairs, least recently used first."""
        return self._data.items()
