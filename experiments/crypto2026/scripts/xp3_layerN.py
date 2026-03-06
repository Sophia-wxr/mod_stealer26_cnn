import subprocess
import time
import signal
import os
import re
import argparse
import os
import numpy as np
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict, replace
from typing import List, Dict, Any

# --- CONFIGURATION FIXE ---
OUTPUT_DIR = "./experiments/crypto2026/logs"
PREFIX = "LAYERN"
ALLOWED_CORES = [4, 5, 6, 7]
MAX_PARALLEL = 4

def create_timestamped_subdir():
    # Format : Année-Mois-Jour_Heure-Minute
    # %Y = 2026, %m = 02, %d = 11, %H = 13, %M = 45
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    dir_name = f"benchmark_{timestamp}"
    return dir_name

@dataclass(frozen=True)
class BenchmarkConfig:
    attack: bool = True
    layer: int = 0
    instance: int = 22
    bound: int = 128
    iterations: int = 64
    seed: int = 1
    stats: bool = True
    cheat: bool = True
    af: str = "gelu,gelu,relu,relu"
    early: bool = False
    turbo: bool = False

# --- PARSER DE LOGS ---
def parse_benchmark_log(file_path: str) -> dict:
    stats = {}
    pattern = re.compile(r"^([\w\.]+):\s*([0-9]*\.?[0-9]+)")
    if not os.path.exists(file_path):
        return stats
    with open(file_path, 'r') as f:
        for line in f:
            match = pattern.match(line.strip())
            if match:
                var_name, var_value = match.group(1), match.group(2)
                stats[var_name] = float(var_value) if '.' in var_value else int(var_value)
    return stats

def run_single_benchmark(config, core_id, timeout, directory: str):
    start_time = time.perf_counter()
    status = "COMPLETED"
    current_pid = os.getpid()
    log_filename = f"{PREFIX}_run_network{config.instance}_pid{current_pid}_core{core_id}_seed{config.seed}.log"
    output_dir = os.path.join(OUTPUT_DIR, directory)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, log_filename)

    # Construction de la commande (on retire timeout d'ici)
    cmd = [
        "taskset", "-c", str(core_id),
        "python", "model_stealer.py",
        "--attack" if config.attack else "",
        "--layer", str(config.layer),
        "--instance", str(config.instance),
        "--bound", str(config.bound),
        "--iterations", str(config.iterations),
        "--seed", str(config.seed),
        "--color", "--skip-bj", "--skip-a0", "--peeloff",
        "--af", str(config.af),
        "--stats" if config.stats else "",
        "--cheat" if config.cheat else "",
        "--early" if config.early else "",
        "--turbo" if config.turbo else "",
    ]
    cmd = [arg for arg in cmd if arg]

    with open(output_file, "w") as f:
        # 1. On lance le processus
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        
        try:
            # 2. On attend proprement
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # 3. LE TIMEOUT EST ARRIVÉ : on envoie SIGTERM (interceptable)
            print(f"[!] Timeout atteint pour PID {proc.pid}. Envoi de SIGTERM...")
            proc.terminate() # Envoie SIGTERM
            
            try:
                # On laisse 5 secondes au script pour finir son cleanup
                proc.wait(timeout=60*10)
                if not config.early:
                    status = "TIMEOUT_GRACEFUL_EXIT"
                else:
                    status = "COMPLETED"
            except subprocess.TimeoutExpired:
                # 4. Si après 5m il est toujours là, on force le KILL
                print(f"[!!!] PID {proc.pid} refuse de mourir. SIGKILL forcé.")
                proc.kill() 
                status = "TIMEOUT_KILLED_FORCED"

    execution_time = time.perf_counter() - start_time
    return {
        "pid": current_pid,
        "config": config,
        "core": core_id,
        "duration": round(execution_time, 3),
        "status": status,
        "log_path": output_file
    }


# --- ORCHESTRATEUR ---
def start_benchmarks(initial_configs: List[BenchmarkConfig], timeout: int, directory: str):
    final_data = []
    todo = list(initial_configs)
    
    with ProcessPoolExecutor(max_workers=MAX_PARALLEL) as executor:
        running_jobs = {}
        
        # Remplissage initial
        for i in range(min(MAX_PARALLEL, len(todo))):
            cfg = todo.pop(0)
            core = ALLOWED_CORES[i]
            running_jobs[executor.submit(run_single_benchmark, cfg, core, timeout, directory)] = core
            
        while running_jobs:
            for future in as_completed(running_jobs):
                core_id = running_jobs.pop(future)
                res = future.result()
                
                if res['status'] != "COMPLETED":
                    new_seed = res['config'].seed + 1000
                    new_cfg = replace(res['config'], seed=new_seed)
                    print(f"[!] Core {core_id} : {res['status']}. Retry avec Seed {new_seed}")
                    running_jobs[executor.submit(run_single_benchmark, new_cfg, core_id, timeout, directory)] = core_id
                else:
                    print(f"[OK] Core {core_id} terminé (PID {res['pid']}) en {res['duration']}s")
                    res['metrics'] = parse_benchmark_log(res['log_path'])
                    final_data.append(res)
                    if todo:
                        next_cfg = todo.pop(0)
                        running_jobs[executor.submit(run_single_benchmark, next_cfg, core_id, timeout, directory)] = core_id
                break 
                
    return final_data

# --- CLI ENTRY POINT ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Runner de Benchmark Crypto2026")
    parser.add_argument("--instance", type=int, default=22, help="ID de l'instance")
    parser.add_argument("--af", type=str, default="gelu,relu,relu", help="Activation functions")
    parser.add_argument("--timer", type=int, default=300, help="Timeout en secondes par run")
    parser.add_argument("--samples", type=int, default=5, help="Nombre total de runs réussis souhaités")
    parser.add_argument("--iterations", type=int, default=64, help="Nombre d'iterations dans le siever")
    parser.add_argument("--layer", type=int, default=1, help="Targeted layer")
    parser.add_argument("--dir", type=str, default=None, help="Sub-directory to store the logs")
    parser.add_argument('--early', default=False, help='Enable a timeout mechanism', action='store_true')
    parser.add_argument("--bound", type=int, default=128, help="Boundary")
    parser.add_argument("--turbo", default=False, help='Enable a timeout mechanism', action='store_true')

    args = parser.parse_args()
    if not args.dir:
        args.dir = create_timestamped_subdir()
    print(f"Logs saved in: {args.dir}")

    # Génération de la liste initiale des configurations
    configs_to_run = [
        BenchmarkConfig(instance=args.instance, af=args.af, seed=10+i, iterations=args.iterations, early=args.early, bound=args.bound, turbo=args.turbo, layer=args.layer) 
        for i in range(args.samples)
    ]

    print(f"--- Lancement de {args.samples} samples (Instance: {args.instance}) ---")
    results = start_benchmarks(configs_to_run, args.timer, args.dir)
    print(f"\n[FINISH] {len(results)} benchmarks collectés.")

    # ~ print(results[0]['metrics'])

    # stats.cheat.nr_weights_layer
    nr_weights_layer = results[0]['metrics']['stats.cheat.nr_weights_layer']
    # stats.cheat.nr_neurons_layer
    nr_neurons_layer = results[0]['metrics']['stats.cheat.nr_neurons_layer']
    # stats.cheat.nr_neurons_identified
    nr_neurons_identified = []
    # stats.cheat.nr_weights_partially_recovered
    nr_weights_partially_recovered = []
    # stats.cheat.nr_weights_fully_recovered
    nr_weights_fully_recovered = []

    for i in range(len(results)):
        nr_neurons_identified += [ results[i]['metrics']['stats.cheat.nr_neurons_identified'] ]
        nr_weights_partially_recovered += [ results[i]['metrics']['stats.cheat.nr_weights_partially_recovered'] ]
        nr_weights_fully_recovered += [ results[i]['metrics']['stats.cheat.nr_weights_fully_recovered'] ]

    summary  = ""
    summary += f"network:{args.instance}"
    summary += " "*4
    summary += f"layer:{args.layer}"
    summary += " "*4
    summary += f"NrOfExperiments:{args.samples}"
    summary += " "*4
    summary += f"nr_neurons_detected:{np.mean(nr_neurons_identified):.2f} / {nr_neurons_layer} ({np.mean(nr_neurons_identified)/nr_neurons_layer*100:.2f}%)"
    summary += " "*4
    summary += f"nr_weights_detected:{np.mean(nr_weights_partially_recovered):.2f} / {nr_weights_layer} ({np.mean(nr_weights_partially_recovered)/nr_weights_layer*100:.2f}%)"
    summary += " "*4
    summary += f"nr_weights_fixed:{np.mean(nr_weights_fully_recovered):.2f} / {nr_weights_layer} ({np.mean(nr_weights_fully_recovered)/nr_weights_layer*100:.2f}%)"
    print(summary)

    # ~ summary += " "*4
    # ~ m1 = np.mean(data_complexity)
    # ~ m2 = min(data_complexity)
    # ~ summary += f"data_complexity: 2^{np.log(m1)/np.log(2):.2f} (min:2^{np.log(m2)/np.log(2):.2f})"
    # ~ 
    # ~ print("----- raw data -----")
    # ~ print(data_complexity)
    # ~ print(eff_nr_neurons_detected)
    # ~ print(eff_nr_params_detected)
    # ~ print(time_sieving)
    # ~ print(time_sig_recovery)
    # ~ print(time_layer_detection)
    # ~ print(time_global)
