"""PyTorch-native training utilities for the Stage 2 -> Stage 7 runtime.

Import submodules directly (e.g. ``thesis_pipeline.training.trainer``). This package
does not re-export them: ``trainer`` depends on ``pipeline.runtime_graph``, which in
turn uses ``training.metrics``, so eager re-exports here create an import cycle.
"""
