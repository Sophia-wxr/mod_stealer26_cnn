#!/usr/bin/env python3
"""
运行模型窃取攻击并在每次运行后输出结果表格。攻击结果写入 JSONL 文件，表格由读取该文件生成。
用法:
  运行攻击（结果写入 --results-file，默认 attack_results.jsonl）:
    python run_attacks_with_table.py --preset 22_23_24_31_lp [--cheat] [--turbo] [--stats]
    python run_attacks_with_table.py --script scripts/xxx.sh [--results-file 结果文件路径]
  仅从已有结果文件生成表格:
    python run_attacks_with_table.py --table-from attack_results.jsonl
"""

import json
import os
import re
import sys
import subprocess
import argparse
import time
from pathlib import Path

# 默认结果文件路径（项目根目录下）
DEFAULT_RESULTS_FILE = "attack_results.jsonl"

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent

# 预定义攻击列表（与 scripts/*.sh 对应）
PRESETS = {
    "22_23_24_31_lp": [
        {"instance": 22, "layer": 0, "bound": 128, "iterations": 64, "seed": 1, "af": None},
        {"instance": 22, "layer": 0, "bound": 128, "iterations": 64, "seed": 2, "af": None},
        {"instance": 22, "layer": 0, "bound": 128, "iterations": 64, "seed": 3, "af": None},
        {"instance": 22, "layer": 0, "bound": 128, "iterations": 64, "seed": 4, "af": None},
        {"instance": 22, "layer": 0, "bound": 128, "iterations": 64, "seed": 1, "af": "selu"},
        {"instance": 22, "layer": 0, "bound": 128, "iterations": 64, "seed": 1, "af": "silu"},
        {"instance": 22, "layer": 0, "bound": 128, "iterations": 64, "seed": 1, "af": "mish"},
        {"instance": 23, "layer": 0, "bound": 128, "iterations": 64, "seed": 1, "af": None},
        {"instance": 23, "layer": 0, "bound": 128, "iterations": 64, "seed": 2, "af": None},
        {"instance": 23, "layer": 0, "bound": 128, "iterations": 64, "seed": 3, "af": None},
        {"instance": 23, "layer": 0, "bound": 128, "iterations": 64, "seed": 4, "af": None},
        {"instance": 24, "layer": 0, "bound": 128, "iterations": 64, "seed": 1, "af": None},
        {"instance": 24, "layer": 0, "bound": 128, "iterations": 64, "seed": 2, "af": None},
        {"instance": 24, "layer": 0, "bound": 128, "iterations": 64, "seed": 3, "af": None},
        {"instance": 24, "layer": 0, "bound": 128, "iterations": 64, "seed": 4, "af": None},
        {"instance": 24, "layer": 0, "bound": 128, "iterations": 64, "seed": 1, "af": "mish"},
        {"instance": 24, "layer": 0, "bound": 128, "iterations": 64, "seed": 1, "af": "silu"},
        {"instance": 24, "layer": 0, "bound": 128, "iterations": 64, "seed": 1, "af": "selu"},
        {"instance": 31, "layer": 0, "bound": 128, "iterations": 128, "seed": 1, "af": None},
        {"instance": 31, "layer": 0, "bound": 128, "iterations": 128, "seed": 2, "af": None},
        {"instance": 31, "layer": 0, "bound": 128, "iterations": 128, "seed": 3, "af": None},
        {"instance": 31, "layer": 0, "bound": 128, "iterations": 128, "seed": 4, "af": None},
        {"instance": 31, "layer": 0, "bound": 128, "iterations": 128, "seed": 4, "af": "selu,silu"},
    ],
    "25_26_lp": [
        {"instance": 25, "layer": 0, "bound": 128, "iterations": 128, "seed": 1, "af": "selu,silu"},
        {"instance": 25, "layer": 0, "bound": 128, "iterations": 128, "seed": 2, "af": "gelu,gelu"},
        {"instance": 25, "layer": 0, "bound": 128, "iterations": 128, "seed": 3, "af": "gelu,silu"},
        {"instance": 25, "layer": 0, "bound": 128, "iterations": 128, "seed": 3, "af": "gelu,silu,gelu"},
        {"instance": 25, "layer": 0, "bound": 128, "iterations": 128, "seed": 4, "af": "gelu,gelu,gelu"},
        {"instance": 25, "layer": 0, "bound": 128, "iterations": 128, "seed": 4, "af": "selu,silu,gelu"},
        {"instance": 25, "layer": 0, "bound": 128, "iterations": 128, "seed": 2, "af": "gelu,gelu,gelu"},
        {"instance": 25, "layer": 0, "bound": 128, "iterations": 128, "seed": 3, "af": "gelu,gelu,gelu,gelu"},
        {"instance": 25, "layer": 0, "bound": 128, "iterations": 128, "seed": 1, "af": "selu,silu,gelu,gelu"},
        {"instance": 26, "layer": 0, "bound": 128, "iterations": 128, "seed": 1, "af": "selu,silu"},
        {"instance": 26, "layer": 0, "bound": 128, "iterations": 128, "seed": 2, "af": "gelu,gelu"},
        {"instance": 26, "layer": 0, "bound": 128, "iterations": 128, "seed": 3, "af": "gelu,silu"},
        {"instance": 26, "layer": 0, "bound": 128, "iterations": 128, "seed": 4, "af": "gelu,gelu,gelu"},
        {"instance": 26, "layer": 0, "bound": 128, "iterations": 128, "seed": 4, "af": "selu,silu,gelu"},
    ],
    "instance_22_hp": [
        {"instance": 22, "layer": 0, "bound": 128, "iterations": 128, "seed": s, "hp": True}
        for s in [1, 2, 3, 4, 20, 21, 22, 23, 24]
    ],
    "layerN_24": [
        {"instance": 24, "layer": 1, "bound": 128, "iterations": 64, "seed": 1, "af": "gelu,gelu,gelu,relu", "peeloff": True},
        {"instance": 24, "layer": 2, "bound": 128, "iterations": 64, "seed": 1, "af": "gelu,gelu,gelu,relu", "peeloff": True},
        {"instance": 24, "layer": 1, "bound": 128, "iterations": 64, "seed": 1337, "af": "gelu,mish,relu,relu", "peeloff": True},
        {"instance": 24, "layer": 1, "bound": 128, "iterations": 64, "seed": 1337, "af": "gelu,gelu,relu,relu", "peeloff": True},
        {"instance": 24, "layer": 1, "bound": 128, "iterations": 64, "seed": 1337, "af": "gelu,gelu,gelu,relu", "peeloff": True},
        {"instance": 24, "layer": 1, "bound": 128, "iterations": 64, "seed": 1337, "af": "silu,silu,relu,relu", "peeloff": True},
        {"instance": 24, "layer": 2, "bound": 128, "iterations": 64, "seed": 1337, "af": "gelu,gelu,gelu,relu", "peeloff": True},
        {"instance": 24, "layer": 3, "bound": 128, "iterations": 64, "seed": 1337, "af": "gelu,gelu,gelu,gelu", "peeloff": True},
    ],
}


def build_command(cfg, extra_args):
    """根据配置构建 model_stealer.py 命令行."""
    cmd = [
        sys.executable,
        "model_stealer.py",
        "--attack",
        "--layer", str(cfg.get("layer", 0)),
        "--instance", str(cfg["instance"]),
        "--bound", str(cfg.get("bound", 128)),
        "--iterations", str(cfg.get("iterations", 64)),
        "--seed", str(cfg.get("seed", 1)),
        "--color",
        "--skip-bj",
        "--skip-a0",
    ]
    if cfg.get("af"):
        cmd += ["--af", cfg["af"]]
    if cfg.get("hp"):
        cmd += ["--hp"]
    if cfg.get("peeloff"):
        cmd += ["--peeloff"]
    cmd.extend(extra_args)
    return cmd


def parse_stdout(text):
    """从攻击标准输出中解析关键结果."""
    out = {
        "failed_msg": None,
        "nr_neurons_extracted": None,
        "nr_params_extracted": None,
        "success_rate": None,
        "timing_total": None,
    }
    for line in text.splitlines():
        line_strip = line.strip()
        if "[!] attack" in line and "failed" in line.lower():
            out["failed_msg"] = line_strip
        if "stats.cheat.nr_neurons_extracted:" in line:
            m = re.search(r"nr_neurons_extracted:\s*(\d+)", line)
            if m:
                out["nr_neurons_extracted"] = int(m.group(1))
        if "stats.cheat.nr_params_extracted:" in line:
            m = re.search(r"nr_params_extracted:\s*(\d+)", line)
            if m:
                out["nr_params_extracted"] = int(m.group(1))
        if "success rate:" in line:
            m = re.search(r"success rate:\s*(\d+)/(\d+)", line)
            if m:
                out["success_rate"] = f"{m.group(1)}/{m.group(2)}"
        if "stats.layer0.timing.total:" in line:
            m = re.search(r"timing\.total:\s*([\d.]+)", line)
            if m:
                out["timing_total"] = float(m.group(1))
    return out


def run_one(cmd, cfg, index, extra_args, timeout_s: int):
    """执行单条攻击并返回结果行."""
    t0 = time.perf_counter()
    timed_out = False
    # timeout_s <= 0 表示不启用超时
    if timeout_s and timeout_s > 0:
        try:
            proc = subprocess.run(
                cmd,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
            stdout = proc.stdout
            stderr = proc.stderr
            returncode = proc.returncode
        except subprocess.TimeoutExpired as e:
            stdout = e.stdout or ""
            stderr = e.stderr or ""
            returncode = None
            timed_out = True
    else:
        proc = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        stdout = proc.stdout
        stderr = proc.stderr
        returncode = proc.returncode

    elapsed = time.perf_counter() - t0
    parsed = parse_stdout((stdout or "") + "\n" + (stderr or ""))

    if timed_out:
        status = "TIMEOUT"
        note = f"timeout>{timeout_s}s"
    else:
        status = "FAIL" if (returncode != 0 or parsed["failed_msg"]) else "OK"
        note = parsed["failed_msg"] or ""

    af_str = (cfg.get("af") or "-") if isinstance(cfg.get("af"), str) else "-"
    if len(af_str) > 12:
        af_str = af_str[:10] + ".."

    row = {
        "index": index,
        "instance": cfg["instance"],
        "layer": cfg.get("layer", 0),
        "seed": cfg.get("seed", "-"),
        "bound": cfg.get("bound", 128),
        "iter": cfg.get("iterations", 64),
        "af": af_str,
        "status": status,
        "time_s": round(elapsed, 2),
        "neurons": parsed["nr_neurons_extracted"],
        "params": parsed["nr_params_extracted"],
        "success_rate": parsed["success_rate"],
        "note": note[:40] + ".." if note and len(note) > 40 else note,
    }
    return row


def format_table(rows, with_cheat=False):
    """将结果行格式化为表格字符串."""
    headers = ["#", "Instance", "Layer", "Seed", "Bound", "Iter", "AF", "Status", "Time(s)"]
    if with_cheat:
        headers += ["Neurons", "Params"]
    headers += ["Note"]

    col_widths = [4, 8, 6, 5, 5, 5, 14, 6, 8]
    if with_cheat:
        col_widths += [8, 8]
    col_widths += [40]
    assert len(col_widths) == len(headers)

    lines = []
    sep = "+" + "+".join("-" * (w + 2) for w in col_widths) + "+"
    lines.append(sep)
    header_line = "|" + "|".join(h.center(col_widths[i]) for i, h in enumerate(headers)) + "|"
    lines.append(header_line)
    lines.append(sep)

    for r in rows:
        cells = [
            str(r["index"]),
            str(r["instance"]),
            str(r["layer"]),
            str(r["seed"]),
            str(r["bound"]),
            str(r["iter"]),
            (r["af"] if r["af"] else "-")[:14],
            r["status"],
            str(r["time_s"]),
        ]
        if with_cheat:
            cells.append(str(r["neurons"]) if r["neurons"] is not None else "-")
            cells.append(str(r["params"]) if r["params"] is not None else "-")
        cells.append((r["note"] or "")[:40])
        line = "|"
        for i, c in enumerate(cells):
            w = col_widths[i]
            line += " " + (c[:w].ljust(w)) + " |"
        lines.append(line)
    lines.append(sep)
    return "\n".join(lines)


def extract_commands_from_script(script_path):
    """从已有 shell 脚本中提取 python model_stealer.py 命令并转为 cfg 列表."""
    path = Path(script_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        return None
    text = path.read_text()
    configs = []
    for line in text.splitlines():
        line = line.strip()
        if "model_stealer.py" not in line or line.startswith("#"):
            continue
        line = re.sub(r"^\s*time\s+", "", line)
        line = re.sub(r"^\s*time\s+unbuffer\s+", "", line)
        if "model_stealer.py" not in line:
            continue
        # 简单解析: --instance N --layer N --bound N --iterations N --seed N --af ...
        cfg = {"instance": 22, "layer": 0, "bound": 128, "iterations": 64, "seed": 1, "af": None}
        for m in re.finditer(r"--instance\s+(\d+)", line):
            cfg["instance"] = int(m.group(1))
        for m in re.finditer(r"--layer\s+(\d+)", line):
            cfg["layer"] = int(m.group(1))
        for m in re.finditer(r"--bound\s+(\d+)", line):
            cfg["bound"] = int(m.group(1))
        for m in re.finditer(r"--iterations\s+(\d+)", line):
            cfg["iterations"] = int(m.group(1))
        for m in re.finditer(r"--seed\s+(\d+)", line):
            cfg["seed"] = int(m.group(1))
        af_m = re.search(r"--af\s+([^\s]+)", line)
        if af_m:
            cfg["af"] = af_m.group(1).strip()
        if "--hp" in line:
            cfg["hp"] = True
        if "--peeloff" in line:
            cfg["peeloff"] = True
        configs.append(cfg)
    return configs if configs else None


def _row_to_serializable(row):
    """保证 row 可 JSON 序列化（用于写入文件）。"""
    out = {}
    for k, v in row.items():
        if v is None or isinstance(v, (bool, int, float, str)):
            out[k] = v
        else:
            out[k] = str(v)
    return out


def append_result_to_file(filepath, row):
    """将单条攻击结果追加写入结果文件（JSONL 格式，每行一个 JSON 对象）。"""
    path = Path(filepath)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(_row_to_serializable(row), ensure_ascii=False) + "\n")


def load_results_from_file(filepath):
    """从结果文件读取全部攻击结果，返回行列表（与 format_table 所需格式一致）。"""
    path = Path(filepath)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            # 统一字段，便于 format_table 使用
            rows.append({
                "index": r.get("index", 0),
                "instance": r.get("instance", 0),
                "layer": r.get("layer", 0),
                "seed": r.get("seed", "-"),
                "bound": r.get("bound", 0),
                "iter": r.get("iter", 0),
                "af": r.get("af", "-"),
                "status": r.get("status", "?"),
                "time_s": r.get("time_s", 0),
                "neurons": r.get("neurons"),
                "params": r.get("params"),
                "success_rate": r.get("success_rate"),
                "note": r.get("note", ""),
            })
    return rows


def table_from_file(filepath, with_cheat=None):
    """从结果文件读取并生成表格字符串。with_cheat 为 None 时根据数据自动推断是否显示 Neurons/Params 列。"""
    rows = load_results_from_file(filepath)
    if not rows:
        return "（结果文件为空或不存在）"
    if with_cheat is None:
        with_cheat = any(
            r.get("neurons") is not None or r.get("params") is not None
            for r in rows
        )
    return format_table(rows, with_cheat=with_cheat)


def main():
    parser = argparse.ArgumentParser(description="运行攻击并输出结果表格")
    parser.add_argument("--preset", type=str, default=None, choices=list(PRESETS.keys()),
                        help="使用预定义攻击集合")
    parser.add_argument("--script", type=str, default=None,
                        help="从 shell 脚本中解析攻击命令列表")
    parser.add_argument("--results-file", type=str, default=DEFAULT_RESULTS_FILE,
                        help="攻击结果写入的 JSONL 文件路径（默认: %(default)s）")
    parser.add_argument("--table-from", type=str, default=None,
                        help="仅从指定结果文件读取并打印表格，不运行攻击")
    parser.add_argument("--cheat", action="store_true", help="传入 --cheat 给 model_stealer")
    parser.add_argument("--turbo", action="store_true", help="传入 --turbo 给 model_stealer")
    parser.add_argument("--stats", action="store_true", help="传入 --stats 给 model_stealer")
    parser.add_argument("--timeout", type=int, default=0, help="单条攻击的超时时间（秒），0 表示不限制")
    parser.add_argument("--limit", type=int, default=0, help="只运行前 N 条（0=全部）")
    args = parser.parse_args()

    # 仅从文件生成表格
    if args.table_from:
        results_path = Path(args.table_from)
        if not results_path.is_absolute():
            results_path = PROJECT_ROOT / results_path
        print(table_from_file(results_path))
        rows = load_results_from_file(results_path)
        if rows:
            ok = sum(1 for r in rows if r.get("status") == "OK")
            print(f"\n成功: {ok}/{len(rows)}  失败: {len(rows)-ok}/{len(rows)}")
        sys.exit(0)

    extra = []
    if args.cheat:
        extra.append("--cheat")
    if args.turbo:
        extra.append("--turbo")
    if args.stats:
        extra.append("--stats")

    if args.script:
        configs = extract_commands_from_script(args.script)
        if not configs:
            print(f"[!] 无法从脚本解析到命令: {args.script}", file=sys.stderr)
            sys.exit(1)
        print(f"[+] 从脚本解析到 {len(configs)} 条攻击命令")
    elif args.preset:
        configs = PRESETS[args.preset]
        print(f"[+] 使用预设 {args.preset}，共 {len(configs)} 条")
    else:
        print("[!] 请指定 --preset 或 --script", file=sys.stderr)
        sys.exit(1)

    if args.limit:
        configs = configs[: args.limit]
        print(f"[+] 限制为前 {args.limit} 条")

    results_path = Path(args.results_file)
    if not results_path.is_absolute():
        results_path = PROJECT_ROOT / results_path
    results_path.parent.mkdir(parents=True, exist_ok=True)
    # 新一轮运行：清空结果文件
    with open(results_path, "w", encoding="utf-8") as _:
        pass
    print(f"[+] 结果将写入: {results_path}")

    for i, cfg in enumerate(configs, start=1):
        cmd = build_command(cfg, extra)
        print(f"\n--- 运行 {i}/{len(configs)}: instance={cfg['instance']} layer={cfg.get('layer',0)} seed={cfg.get('seed',1)} ---")
        row = run_one(cmd, cfg, i, extra, timeout_s=args.timeout)
        append_result_to_file(results_path, row)
        print(table_from_file(results_path, with_cheat=args.cheat))

    print("\n" + "=" * 60)
    print("最终结果汇总")
    print("=" * 60)
    print(table_from_file(results_path, with_cheat=args.cheat))
    rows = load_results_from_file(results_path)
    if rows:
        ok = sum(1 for r in rows if r["status"] == "OK")
        print(f"\n成功: {ok}/{len(rows)}  失败: {len(rows)-ok}/{len(rows)}")


if __name__ == "__main__":
    main()
