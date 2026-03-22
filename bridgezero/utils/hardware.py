"""Auto-detect hardware and select appropriate training config."""

from __future__ import annotations

import os
import multiprocessing
from dataclasses import dataclass
from pathlib import Path

CONFIG_DIR = Path(__file__).parent.parent.parent / "config" / "hardware"


@dataclass
class HardwareInfo:
    gpu_name: str
    gpu_vram_gb: float
    gpu_count: int
    cpu_name: str
    cpu_cores: int

    @property
    def recommended_profile(self) -> str:
        """Select best matching hardware profile."""
        if self.gpu_count >= 2 and self.gpu_vram_gb >= 40:
            return "a100x2_epyc"
        elif self.gpu_vram_gb >= 16:
            return "a4000_xeon"
        else:
            return "auto"

    def scale_config(self) -> dict:
        """Compute runtime scaling parameters based on detected hardware."""
        vram = self.gpu_vram_gb
        cores = self.cpu_cores
        gpus = self.gpu_count

        # Parallel envs: ~100 per CPU core, capped by VRAM
        envs_by_cpu = cores * 100
        envs_by_vram = int(vram / 16 * 1024)  # 1024 per 16GB
        parallel_envs = min(envs_by_cpu, envs_by_vram)
        parallel_envs = max(256, (parallel_envs // 256) * 256)  # round to 256

        # Batch size: scale with VRAM
        supervised_batch = min(int(vram / 16 * 1024), 8192)
        supervised_batch = max(256, (supervised_batch // 256) * 256)

        ppo_batch = min(int(vram / 16 * 128), 512)
        ppo_batch = max(64, (ppo_batch // 64) * 64)

        # PIMC worlds: scale with VRAM and GPU speed
        pimc_worlds = 30
        if vram >= 40:
            pimc_worlds = 100
        elif vram >= 24:
            pimc_worlds = 75
        elif vram >= 16:
            pimc_worlds = 50

        # Population: scale with total compute
        pop_size = 4
        if gpus >= 2 and vram >= 40:
            pop_size = 16
        elif vram >= 24:
            pop_size = 8

        # Dataloader workers
        num_workers = min(cores - 2, 16)
        num_workers = max(2, num_workers)

        return {
            "parallel_envs": parallel_envs,
            "supervised_batch_size": supervised_batch,
            "ppo_batch_size": ppo_batch,
            "pimc_worlds": pimc_worlds,
            "population_size": pop_size,
            "num_workers": num_workers,
        }


def detect_hardware() -> HardwareInfo:
    """Detect available hardware."""
    gpu_name = "none"
    gpu_vram_gb = 0.0
    gpu_count = 0

    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    except ImportError:
        pass

    cpu_name = "unknown"
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu_name = line.split(":")[1].strip()
                    break
    except (FileNotFoundError, PermissionError):
        pass

    cpu_cores = multiprocessing.cpu_count()

    return HardwareInfo(
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        gpu_count=gpu_count,
        cpu_name=cpu_name,
        cpu_cores=cpu_cores,
    )


def print_hardware_summary() -> None:
    """Print detected hardware and recommended config."""
    info = detect_hardware()
    scaled = info.scale_config()

    print(f"{'=' * 60}")
    print(f"  BridgeZero Hardware Detection")
    print(f"{'=' * 60}")
    print(f"  GPU:  {info.gpu_name} ({info.gpu_vram_gb:.1f} GB) x{info.gpu_count}")
    print(f"  CPU:  {info.cpu_name} ({info.cpu_cores} cores)")
    print(f"  Profile: {info.recommended_profile}")
    print(f"{'─' * 60}")
    print(f"  Parallel envs:     {scaled['parallel_envs']}")
    print(f"  Supervised batch:  {scaled['supervised_batch_size']}")
    print(f"  PPO batch:         {scaled['ppo_batch_size']}")
    print(f"  PIMC worlds:       {scaled['pimc_worlds']}")
    print(f"  Population size:   {scaled['population_size']}")
    print(f"  Dataloader workers:{scaled['num_workers']}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    print_hardware_summary()
