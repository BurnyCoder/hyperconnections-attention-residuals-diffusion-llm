"""Run the archive review's test selection without executing study models."""

import os
import sys
from pathlib import Path

# These modules have been inspected for archive-only tests. A blanket pytest run
# can execute models even with CUDA hidden. Review additions before including them.
FILES = """
analysis archived_publication audit_sensitivity brief chat combinations comparisons
completed_models compute cost_reporting denoising_art endpoints examples exposure
heldout_reproduction highlights independent_release inference_resources mechanisms
observer paired_animation pairwise parameters probe_check profiles readme reports
research_views sampling_trace secondary_influence snapshot status_tables summary_results
target_overlap template_cues token_replay trajectories validation_archive validation_effects window_scope
"""
CASES = {
    "continuation": "precommitted_roster_and_original_results preflight_lineage protected_origin_requires_every_digest",
    "data": "cross_split_screen whole_pass_before_repeating balanced_paired_reasons",
    "evaluation_scope": "amendment_retains_the_original_order_and_training_design no_forecast_or_timing_for_deferred_jobs",
    "integrity": "block_msar_recovery recover_metrics paired_control_replay mask_counts_and_updates",
    "objective": "corrupt",
    "score_audit": "replay_tokens policy_order pair_replay control_recovery_requires_exact_log generation_replay",
}


class ArchiveOnly:
    """Reject imports of the model, training and live scoring paths during collection too."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        blocked = "diagnose kernels msar_gpu residuals balance engine model score train evaluate reproduce browser_verify"
        if fullname == "onnxruntime" or fullname in {f"residual_lab.{name}" for name in blocked.split()}:
            raise RuntimeError(f"Outside the scope of this test selection: {fullname}")


def refuse_execution(*args, **kwargs):
    """Shared reporting imports include torch and NVML, but no calls are needed."""
    raise RuntimeError("Unexpected module forward pass or GPU initialization")


def main():
    """Use explicit node IDs for tests in mixed files, per https://docs.pytest.org/en/stable/how-to/usage.html."""
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.meta_path.insert(0, ArchiveOnly())
    import pynvml
    import pytest
    import torch

    torch.nn.Module._call_impl = torch.cuda._lazy_init = pynvml.nvmlInit = refuse_execution
    files = [f"tests/test_{name}.py" for name in FILES.split()]
    nodes = [f"tests/test_{name}.py::test_{case}" for name, cases in CASES.items() for case in cases.split()]
    return pytest.main(["-q", "-p", "no:cacheprovider", *files, *nodes])


if __name__ == "__main__":
    sys.exit(main())
