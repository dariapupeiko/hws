"""Profile CNN training operations on CPU."""
from pathlib import Path

import torch

from digits_mlops.data import prepare_dataset
from digits_mlops.train import TrainConfig, run_training


def main():
    Path("reports").mkdir(exist_ok=True)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        run_training(
            prepare_dataset(), TrainConfig(epochs=1),
            "artifacts/debug.pt", "reports/debug.json",
        )
    Path("reports/torch_profile.txt").write_text(
        prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20)
    )
    prof.export_chrome_trace("reports/trace.json")


if __name__ == "__main__":
    main()
