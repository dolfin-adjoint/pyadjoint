import pytest

pytest.importorskip("ROL")

from pyadjoint.optimization.rol_solver import ROLVector


class TwoRankComm:
    """A communicator on which the other rank has the partial result 7.0."""

    def allgather(self, value):
        return [value, 7.0]


class Entry:
    def __init__(self, values, comm=None):
        self.values = values
        if comm is not None:
            self.comm = comm

    def _reduce(self, r, r0):
        for v in self.values:
            r0 = r(v, r0)
        return r0


def test_reduce_over_all_ranks():
    distributed = Entry([1.0, 2.0], comm=TwoRankComm())
    replicated = Entry([4.0])
    vec = ROLVector([distributed, replicated])
    assert vec.reduce(lambda a, r: a + r, 0.0) == 1.0 + 2.0 + 7.0 + 4.0
