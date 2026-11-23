"""Co-authored with Claude Opus 5.5"""

import pytest

from src import opcount


def test_nothing_is_recorded_outside_a_block():
    opcount.record("stage", mul=5)
    with opcount.counting() as ops:
        pass
    opcount.record("stage", mul=5)
    assert ops.stages() == []


def test_records_with_repetition():
    with opcount.counting() as ops:
        opcount.record("a", mul=2, add=3, times=4)
        opcount.record("b", reads=7, compare=1)
    assert ops.get("a", "mul") == 8 and ops.get("a", "add") == 12
    assert ops.flops() == 20 and ops.flops(["b"]) == 0
    assert ops.total("reads") == 7
    assert ops.as_dict()["b"] == {"mul": 0, "add": 0, "reads": 7, "compare": 1}


def test_blocks_are_independent():
    with opcount.counting() as outer:
        opcount.record("a", mul=1)
        with opcount.counting() as inner:
            opcount.record("a", mul=10)
        opcount.record("a", mul=1)
    with opcount.counting() as fresh:
        pass
    assert outer.get("a", "mul") == 2
    assert inner.get("a", "mul") == 10
    opcount.record("a", mul=100)
    assert fresh.stages() == []
    assert outer.get("a", "mul") == 2 and inner.get("a", "mul") == 10


def test_block_resets_after_an_exception():
    with pytest.raises(RuntimeError):
        with opcount.counting() as ops:
            raise RuntimeError
    opcount.record("a", mul=1)
    assert ops.stages() == []


def test_rejects_unknown_kind():
    with opcount.counting(), pytest.raises(ValueError):
        opcount.record("a", divisions=1)


def test_cost_formulas():
    assert opcount.fft(8) == {"mul": 48, "add": 72}
    assert opcount.sort(8) == {"compare": 24}
    assert opcount.sort(1) == {}
    assert opcount.select(1024) == {"compare": 1024}
    assert opcount.select(1) == {}
    assert opcount.fast_dct_iv(1024) == {"mul": 4096 + 9216, "add": 2048 + 13824}
    with pytest.raises(ValueError):
        opcount.fft(12)
