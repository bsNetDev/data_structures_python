from __future__ import annotations

from collections import deque
from typing import Generic, Iterable, Iterator, TypeVar

T = TypeVar("T")


class Stack(Generic[T]):
    """LIFO stack: O(1) push, pop, and peek using a deque."""

    __slots__ = ("_items",)

    def __init__(self, iterable: Iterable[T] | None = None) -> None:
        self._items: deque[T] = deque(iterable or ())

    def __len__(self) -> int:
        return len(self._items)

    def __bool__(self) -> bool:
        return bool(self._items)

    def __iter__(self) -> Iterator[T]:
        yield from reversed(self._items)

    def push(self, item: T) -> None:
        self._items.append(item)

    def pop(self) -> T:
        if not self._items:
            raise IndexError("pop from empty stack")
        return self._items.pop()

    def peek(self) -> T:
        if not self._items:
            raise IndexError("peek from empty stack")
        return self._items[-1]

    def clear(self) -> None:
        self._items.clear()
