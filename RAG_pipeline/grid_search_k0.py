
import os
import itertools
import subprocess
from datetime import datetime

TEMPS = [0.0, 0.1, 0.2, 0.3]
TOP_PS = [0.9, 0.95]
MAX_TOKS = [250, 500]
REPETITIONS = [1.0, 1.1, 1.2]
THINKINGS = [True, False]
MODEL_LABELS = ["medical", "general"]

def run_id(t, tp, mt, rp, th):
    th_bit = 1 if th else 0
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"T{t}_TP{tp}_MT{mt}_RP{rp}_TH{th_bit}__{ts}"

def main():
    root = "grid_outputs"
    os.makedirs(root, exist_ok=True)

    combos = list(itertools.product(TEMPS, TOP_PS, MAX_TOKS, REPETITIONS, THINKINGS))
    total = len(MODEL_LABELS) * len(combos)
    n = 0

    for model_label in MODEL_LABELS:
        for (t, tp, mt, rp, th) in combos:
            n += 1
            runname = run_id(t, tp, mt, rp, th)
            out_root = os.path.join(root, model_label, "k0", runname)
            os.makedirs(out_root, exist_ok=True)

            cmd = [
                "python", "benchmark_k0.py",
                "--model", model_label,
                "--temperature", str(t),
                "--top_p", str(tp),
                "--max_tokens", str(mt),
                "--repetition_penalty", str(rp),
                "--enable_thinking", "true" if th else "false",
                "--out-root", out_root,
            ]
            pretty = " ".join([f'"{c}"' if " " in c else c for c in cmd])
            print(f"[{n}/{total}] {model_label} | {runname}")
            print("   ", pretty)

            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as e:
                print(f"   ❌ Échec run {runname}: {e}")

    print("✅ Grid k=0 terminé.")

if __name__ == "__main__":
    main()
