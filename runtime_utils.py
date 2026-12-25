import json
from pathlib import Path
import time
import torch


def resolve_device(requested: str = "auto") -> torch.device:
    """Use CUDA when available (lab machine), otherwise fall back to CPU."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        return round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
    return 0.0


def save_runtime_log(
    out_dir: Path,
    method: str,
    dataset: str,
    device: torch.device,
    wall_seconds: float,
    peak_vram_mb: float,
) -> dict[str, str | float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, str | float] = {
        "method": method,
        "dataset": dataset,
        "device": str(device),
        "wall_seconds": round(wall_seconds, 4),
        "peak_vram_mb": peak_vram_mb,
    }
    (out_dir / "metrics_runtime.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    return record


class RunTimer:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.wall_seconds = 0.0
        self.peak_vram_mb = 0.0
        self._start = 0.0

    def __enter__(self) -> "RunTimer":
        reset_peak_memory(self.device)
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.wall_seconds = time.perf_counter() - self._start
        self.peak_vram_mb = get_peak_vram_mb(self.device)
