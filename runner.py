
import os, time, json, random, traceback
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import psutil

# Optional energy & quantum libs
try:
    import pyRAPL
    pyRAPL.setup()
    HAVE_RAPL = True
except Exception:
    HAVE_RAPL = False

try:
    from qiskit import QuantumCircuit, transpile
    HAVE_QISKIT = True
except Exception:
    HAVE_QISKIT = False

# === Paths ===
ROOT = Path(os.getcwd())
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"
RESULTS.mkdir(exist_ok=True)
CHECKPOINTS.mkdir(exist_ok=True)
LOGFILE = ROOT / "log.txt"
STATEFILE = CHECKPOINTS / "state.json"

# === Config ===
AGENTS = ["ppo", "sac", "ddpg"]
PHASES = [
    {"name": "EARLY", "train_episodes": 1500, "test_episodes": 4000},
    {"name": "MID", "train_episodes": 2000, "test_episodes": 6000},
    {"name": "FINAL", "train_episodes": 2500, "test_episodes": 8000},
]
WORKLOADS = ["math-heavy", "mixed", "io-heavy", "idle"]
CHECKPOINT_INTERVAL = 50
EPISODE_DURATION = 10  # seconds per episode workload
REWARD_WEIGHTS = {"alpha": 1.0, "beta": 0.5, "delta": 0.3, "eta": 0.1}

# === Helpers ===
def ts(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def log(msg: str):
    line = f"[{ts()}] {msg}"
    print(line, flush=True)
    with open(LOGFILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def load_state():
    if STATEFILE.exists():
        try:
            with open(STATEFILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"phase_idx": 0, "agent_idx": 0, "episode": 0}

def save_state(state):
    tmp = STATEFILE.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f)
    os.replace(tmp, STATEFILE)

def read_temp():
    try:
        temps = psutil.sensors_temperatures()
        if not temps:
            return None
        key = list(temps.keys())[0]
        return float(np.mean([t.current for t in temps[key] if hasattr(t, "current")]))
    except Exception:
        return None

def cpu_load(pattern, duration=EPISODE_DURATION):
    t0 = time.time()
    if pattern == "math-heavy":
        while time.time() - t0 < duration:
            _ = np.dot(np.random.rand(300,300), np.random.rand(300,300))
    elif pattern == "mixed":
        while time.time() - t0 < duration:
            _ = np.dot(np.random.rand(150,150), np.random.rand(150,150))
            time.sleep(0.3)
    elif pattern == "io-heavy":
        with open("temp_io.txt","w",encoding="utf-8") as f:
            for _ in range(20000):
                f.write(str(random.random())+"\n")
    else:
        time.sleep(duration)
    return psutil.cpu_percent(interval=0.1)

def measure_energy(func):
    """Decorator to measure energy with pyRAPL if available"""
    def wrapper(*args, **kw):
        if HAVE_RAPL:
            m = pyRAPL.Measurement("cpu")
            m.begin()
            res = func(*args, **kw)
            m.end()
            e = getattr(m.result, "pkg", 0.0)
        else:
            t0 = time.time(); res = func(*args, **kw)
            e = (time.time()-t0) * (20 + psutil.cpu_percent()/5.0)  # rough est J
        return res, e
    return wrapper

@measure_energy
def execute_workload(pattern):
    util = cpu_load(pattern)
    return util

def simulate_quantum_metrics(circuit_family="Random", qubits=10):
    """Return synthetic or Qiskit-based circuit metrics"""
    if HAVE_QISKIT:
        qc = QuantumCircuit(qubits)
        for i in range(qubits):
            qc.h(i)
            qc.cx(i, (i+1)%qubits)
        depth_before = qc.depth()
        tqc = transpile(qc, optimization_level=1)
        depth_after = tqc.depth()
        swaps = max(0, depth_after - depth_before)
        fidelity = np.exp(-0.002*depth_after)
        return depth_before, depth_after, swaps, fidelity
    else:
        depth_before = random.randint(50,150)
        depth_after = depth_before - random.randint(5,25)
        swaps = random.randint(5,20)
        fidelity = round(random.uniform(0.93,0.99),3)
        return depth_before, depth_after, swaps, fidelity

# === Main Loop ===
def run():
    state = load_state()
    total_start = datetime.now()
    log("=== Experiment start ===")
    for p_idx in range(state["phase_idx"], len(PHASES)):
        phase = PHASES[p_idx]
        log(f"[SYSTEM] Starting phase {phase['name']}")
        for a_idx in range(state["agent_idx"], len(AGENTS)):
            agent = AGENTS[a_idx]
            csv_path = RESULTS / f"{agent}_results.csv"
            df = []
            log(f"[AGENT] {agent} begins ({phase['name']})")
            n_episodes = phase["train_episodes"] + phase["test_episodes"]
            for ep in range(state["episode"], n_episodes):
                try:
                    pattern = random.choice(WORKLOADS)
                    util, energy = execute_workload(pattern)
                    cpu_temp = read_temp()
                    depth_b, depth_a, swaps, fidelity = simulate_quantum_metrics()
                    reward = (
                        REWARD_WEIGHTS["alpha"] * fidelity
                        - REWARD_WEIGHTS["beta"] * (energy/100)
                        - REWARD_WEIGHTS["delta"] * (depth_a/1000)
                        - REWARD_WEIGHTS["eta"] * (util/100)
                    )
                    row = {
                        "timestamp_iso": datetime.now().isoformat(),
                        "date": datetime.now().date().isoformat(),
                        "phase": phase["name"],
                        "episode": ep+1,
                        "agent": agent,
                        "workload_pattern": pattern,
                        "cpu_util_pct": util,
                        "energy_j": round(energy,2),
                        "cpu_temp_c": cpu_temp,
                        "depth_before": depth_b,
                        "depth_after": depth_a,
                        "swaps_after": swaps,
                        "fidelity_total": fidelity,
                        "reward": reward
                    }
                    df.append(row)
                    log(f"[{phase['name']}][{agent}] Ep {ep+1}/{n_episodes} | "
                        f"Pattern:{pattern} CPU:{util:.1f}% Energy:{energy:.2f}J "
                        f"Depth:{depth_a} Fid:{fidelity:.3f} R:{reward:.3f}")
                    # checkpoint save
                    if (ep+1) % CHECKPOINT_INTERVAL == 0:
                        pd.DataFrame(df).to_csv(csv_path, mode='a', index=False, header=not csv_path.exists())
                        df.clear()
                        state.update({"phase_idx": p_idx, "agent_idx": a_idx, "episode": ep+1})
                        save_state(state)
                except KeyboardInterrupt:
                    log("[INTERRUPT] User stopped, saving progress.")
                    pd.DataFrame(df).to_csv(csv_path, mode='a', index=False, header=not csv_path.exists())
                    save_state(state)
                    return
                except Exception as e:
                    log(f"[ERROR] {e}")
                    traceback.print_exc()
            # flush remaining
            if df:
                pd.DataFrame(df).to_csv(csv_path, mode='a', index=False, header=not csv_path.exists())
            # reset episode counter for next agent
            state["episode"] = 0
            save_state(state)
            log(f"[AGENT] {agent} finished {phase['name']}")
        state["agent_idx"] = 0
        save_state(state)
        log(f"[SYSTEM] Phase {phase['name']} completed.")
    total_time = datetime.now() - total_start
    log(f"=== All phases complete. Total duration: {total_time} ===")

if __name__ == "__main__":
    run()
