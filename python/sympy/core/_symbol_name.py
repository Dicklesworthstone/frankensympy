"""Non-symbolic string metadata for structured symbolic objects."""

from . import Atom


class Str(Atom):
    """A string atom, distinct from a scalar Symbol with the same spelling."""

    __slots__ = ("name",)

    def __new__(cls, name):
        if type(name) is not str:
            raise TypeError("name should be a string")
        obj = object.__new__(cls)
        object.__setattr__(obj, "name", name)
        return obj

    def __init__(self, name):
        pass

    def __setattr__(self, name, value):
        raise AttributeError("string atoms are immutable")

    @property
    def args(self):
        return ()

    @property
    def free_symbols(self):
        return set()

    def __eq__(self, other):
        return type(other) is type(self) and self.name == other.name

    def __hash__(self):
        return hash((type(self), self.name))

    def __str__(self):
        return self.name

    __repr__ = __str__

    def _srepr(self):
        return f"Str({self.name!r})"

    def sort_key(self, order=None):
        return (2, "Str", (self.name,))

    def doit(self, **hints):
        return self

    def __reduce_ex__(self, protocol):
        return type(self), (self.name,)


Str.__module__ = "sympy.core.symbol"
