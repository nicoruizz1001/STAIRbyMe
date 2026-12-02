"""Roadmap 1.8 / 1.10 — verify environment, GPU, seeding and tracking; write results/env_report.json.

Usage:  python scripts/check_env.py [--no-mlflow]
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
import time

from adaptive_stair.utils.config import REPO_ROOT, load_config
from adaptive_stair.utils.logging_utils import get_logger
from adaptive_stair.utils.seed import set_seed

PACKAGES = [
    "torch", "transformers", "peft", "accelerate", "bitsandbytes", "datasets", "huggingface_hub",
    "pandas", "pyarrow", "numpy", "rank_bm25", "sentence_transformers", "faiss", "sklearn",
    "xgboost", "lightgbm", "scipy", "mlflow", "yaml",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    log = get_logger("check_env", cfg["logging"]["level"])
    report: dict = {"python": sys.version.split()[0], "platform": platform.platform(), "packages": {}}

    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            report["packages"][name] = getattr(mod, "__version__", "installed")
        except Exception as e:  # noqa: BLE001
            report["packages"][name] = f"MISSING ({type(e).__name__})"
    missing = [k for k, v in report["packages"].items() if str(v).startswith("MISSING")]

    import numpy as np
    import torch

    gpu: dict = {"cuda_available": torch.cuda.is_available(), "torch_cuda": torch.version.cuda}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        gpu.update(
            name=props.name,
            total_mem_gb=round(total / 2**30, 2),
            free_mem_gb=round(free / 2**30, 2),
            compute_capability=f"{props.major}.{props.minor}",
            bf16_supported=torch.cuda.is_bf16_supported(),
            cudnn=torch.backends.cudnn.version(),
        )
        # Tiny matmul benchmark (fp16) as a sanity/throughput check.
        a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            a @ a
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gpu["fp16_matmul_tflops"] = round(20 * 2 * 4096**3 / dt / 1e12, 1)
        del a
        torch.cuda.empty_cache()
    report["gpu"] = gpu

    # Seed reproducibility check.
    set_seed(cfg["seed"], cfg["deterministic"])
    x1 = (np.random.rand(3).tolist(), torch.rand(3).tolist())
    set_seed(cfg["seed"], cfg["deterministic"])
    x2 = (np.random.rand(3).tolist(), torch.rand(3).tolist())
    report["seed_reproducible"] = x1 == x2

    if not args.no_mlflow:
        import mlflow

        from adaptive_stair.utils.tracking import start_run

        with start_run(cfg, run_name="env_check", tags={"phase": "1"}) as run:
            mlflow.log_metric("seed_reproducible", float(report["seed_reproducible"]))
            if "fp16_matmul_tflops" in gpu:
                mlflow.log_metric("fp16_matmul_tflops", gpu["fp16_matmul_tflops"])
            report["mlflow_run_id"] = run.info.run_id

    out = REPO_ROOT / cfg["paths"]["results"] / "env_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("Environment report:\n%s", json.dumps(report, indent=2))
    log.info("Wrote %s", out)

    ok = not missing and report["seed_reproducible"] and gpu["cuda_available"]
    if missing:
        log.error("Missing packages: %s", missing)
    if not gpu["cuda_available"]:
        log.error("CUDA not available")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
