from __future__ import annotations

from thesis_pipeline.config import load_config
from thesis_pipeline.experiment.layout import ensure_stage2_layout


def main() -> None:
    _, paths = load_config()
    layout = ensure_stage2_layout(paths.outputs_dir)
    print(f"initialized={layout.root}")


if __name__ == "__main__":
    main()
