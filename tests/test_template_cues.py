"""Verify the cue and its counterexample without running a model."""

from residual_lab.probe_check import solve
from residual_lab.template_cues import cue, exchange, summary


def test_swapping_bindings_changes_truth_but_preserves_cue():
    """Keep location order, the placement and the question identical."""
    for text in (
        "The basket was in the garden. The hat was in the kitchen. Tom left the toy in the basket.",
        "Tom left the doll in the bag. The basket was in the room. The bag was in the forest.",
    ):
        prompt = text + (" The toy was in the" if "toy" in text else " The doll was in the")
        swapped = exchange(prompt)
        assert exchange(swapped) == prompt
        assert cue(prompt) == cue(swapped) == solve(prompt)[0]
        assert solve(swapped)[0] != cue(swapped)


def test_all_container_pairs_and_both_placement_orders_are_counted():
    """A rule based on the frozen template should break on the negative control."""
    result = summary()
    full = result["original"]
    assert full["pairs"] == result["swapped"]["pairs"] > 0
    assert full["correct_pairs"] == full["pairs"]
    assert result["swapped"]["correct_prompts"] == 0
    assert result["simple"]["correct_pairs"] * 2 == full["pairs"]
    assert result["simple"]["correct_prompts"] * 2 == 3 * full["pairs"]
