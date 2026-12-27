"""Verify reporting boundary cases without running any models."""

import pytest

from residual_lab.inference_resources import measure
from residual_lab.interpretation import overview


def test_warmups_cannot_hide_a_timed_example():
    job = dict(batch=2, samples=2, elapsed_s=1.0, rule="left", resources=dict(allocated_gib=1, reserved_gib=1))
    timed = dict(rep=0, batch_s=1.0, sensors=dict(utc="sample"))
    warmup = dict(timed, rep=-1)
    with pytest.raises(ValueError, match="Inconsistent"):
        measure(job, [warmup, timed, timed, timed])
    with pytest.raises(ValueError, match="duration"):
        measure(dict(job, elapsed_s=0), [dict(timed, batch_s=0)] * 2)


def test_first_wave_summary_does_not_report_later_measurements():
    item = {"by_seed": {"17": 0.1}}
    statement = overview({"analysis": {"test": {"masked.G": item, "D": item}}})
    assert "continuation loss" in statement
    assert "resumed training" not in statement
