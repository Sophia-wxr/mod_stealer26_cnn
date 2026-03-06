#!/usr/bin/env python3

import os
import sys
import json
import time
import subprocess
from pathlib import Path
from datetime import datetime

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


ATTACK_CONFIGS = [
    # Dense-tail attacks (Flatten+Dense)
    {
        "model_name": "mnist_cnn_small",
        "mode": "dense_tail",
        "model_path": "models/cnn/mnist_cnn_small.h5",
        "layer": 0,
        "iterations": 256,
        "bound": 128,
    },
    {
        "model_name": "mnist_cnn_medium",
        "mode": "dense_tail",
        "model_path": "models/cnn/mnist_cnn_medium.h5",
        "layer": 0,
        "iterations": 256,
        "bound": 128,
    },
    {
        "model_name": "cifar10_cnn_small",
        "mode": "dense_tail",
        "model_path": "models/cnn/cifar10_cnn_small.h5",
        "layer": 0,
        "iterations": 256,
        "bound": 128,
    },
    {
        "model_name": "cifar10_cnn_medium",
        "mode": "dense_tail",
        "model_path": "models/cnn/cifar10_cnn_medium.h5",
        "layer": 0,
        "iterations": 256,
        "bound": 128,
    },
    # Full-CNN attacks (Conv+Dense fully expanded)
    {
        "model_name": "mnist_cnn_small",
        "mode": "full",
        "model_path": "models/cnn/mnist_cnn_small.h5",
        "layer": 0,
        "iterations": 256,
        "bound": 128,
    },
    {
        "model_name": "mnist_cnn_medium",
        "mode": "full",
        "model_path": "models/cnn/mnist_cnn_medium.h5",
        "layer": 0,
        "iterations": 256,
        "bound": 128,
    },
    {
        "model_name": "cifar10_cnn_small",
        "mode": "full",
        "model_path": "models/cnn/cifar10_cnn_small.h5",
        "layer": 0,
        "iterations": 128,
        "bound": 64,
    },
    {
        "model_name": "cifar10_cnn_medium",
        "mode": "full",
        "model_path": "models/cnn/cifar10_cnn_medium.h5",
        "layer": 0,
        "iterations": 128,
        "bound": 64,
    },
]


def run_attack(cfg):
    model_path = ROOT / cfg["model_path"]
    if not model_path.exists():
        print(f"[!] Skipping {cfg['model_name']} ({cfg['mode']}): {model_path} not found")
        return None

    if cfg["mode"] == "dense_tail":
        mode_flag = "--cnn-model-dense-tail"
    else:
        mode_flag = "--cnn-model-full"

    cmd = [
        sys.executable,
        "model_stealer.py",
        "--attack",
        "--layer",
        str(cfg["layer"]),
        "--iterations",
        str(cfg["iterations"]),
        "--bound",
        str(cfg["bound"]),
        mode_flag,
        str(model_path),
    ]

    print(f"[+] Running attack: {cfg['model_name']} ({cfg['mode']}), layer={cfg['layer']}, "
          f"iterations={cfg['iterations']}, bound={cfg['bound']}")
    print("    Command:", " ".join(cmd))

    # Prepare log files
    logs_dir = ROOT / "logs" / "cnn_attacks"
    logs_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{cfg['model_name']}_{cfg['mode']}_layer{cfg['layer']}_it{cfg['iterations']}_b{cfg['bound']}"
    stdout_path = logs_dir / f"{tag}.stdout.txt"
    stderr_path = logs_dir / f"{tag}.stderr.txt"

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    t1 = time.perf_counter()

    duration = t1 - t0
    success = proc.returncode == 0

    # Write raw stdout/stderr to files for debugging
    stdout_path.write_text(proc.stdout or "", encoding="utf-8")
    stderr_path.write_text(proc.stderr or "", encoding="utf-8")

    if not success:
        print(f"[!] Attack failed for {cfg['model_name']} ({cfg['mode']}) "
              f"with return code {proc.returncode}")
        print(f"    See logs:\n"
              f"      stdout: {stdout_path}\n"
              f"      stderr: {stderr_path}")

    # Append JSON log
    log_entry = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "model_name": cfg["model_name"],
        "mode": cfg["mode"],
        "layer": cfg["layer"],
        "iterations": cfg["iterations"],
        "bound": cfg["bound"],
        "model_path": str(model_path),
        "return_code": proc.returncode,
        "success": success,
        "duration_sec": duration,
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
    }
    log_path = ROOT / "attack_results.jsonl"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    return log_entry


def print_table(results):
    if not results:
        print("[!] No attack results to display.")
        return

    headers = [
        "model",
        "mode",
        "layer",
        "iter",
        "bound",
        "success",
        "duration(s)",
        "ret",
    ]
    rows = []
    for r in results:
        rows.append(
            [
                r["model_name"],
                r["mode"],
                r["layer"],
                r["iterations"],
                r["bound"],
                "✔" if r["success"] else "✘",
                f"{r['duration_sec']:.1f}",
                r["return_code"],
            ]
        )

    # Compute column widths
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))

    def fmt_row(cells):
        return " | ".join(str(c).ljust(widths[i]) for i, c in enumerate(cells))

    sep = "-+-".join("-" * w for w in widths)

    print("\n=== Attack Summary Table ===")
    print(fmt_row(headers))
    print(sep)
    for row in rows:
        print(fmt_row(row))
    print("============================\n")


def main():
    results = []
    for cfg in ATTACK_CONFIGS:
        r = run_attack(cfg)
        if r is not None:
            results.append(r)

    print_table(results)


if __name__ == "__main__":
    main()

