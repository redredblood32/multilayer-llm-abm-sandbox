"""Re-iterable eligible pairs without a retained all-pairs list."""
from collections.abc import Sequence
from itertools import islice


class PairStream(Sequence):
    def __init__(self, factory):
        self._factory = factory
        self._count = None

    def __iter__(self):
        return iter(self._factory())

    def __len__(self):
        if self._count is None:
            self._count = sum(1 for _ in self)
        return self._count

    def __bool__(self):
        return next(iter(self), None) is not None

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step < 0:
                return list(self)[index]  # Compatibility only; production walks forward.
            return list(islice(self, start, stop, step))
        if index < 0:
            index += len(self)
        if index < 0:
            raise IndexError(index)
        sentinel = object()
        value = next(islice(self, index, index + 1), sentinel)
        if value is sentinel:
            raise IndexError(index)
        return value

    def __eq__(self, other):
        if not isinstance(other, Sequence):
            return NotImplemented
        return len(self) == len(other) and all(a == b for a, b in zip(self, other))
