import subprocess
import sys

STEPS = [
    "scripts/run_all.py",
    "scripts/make_figures.py",
    "scripts/report_numbers.py",
    "scripts/figures_heatmap.py",
    "scripts/demo_prototip.py",
]

extra = sys.argv[1:]                       #arg dupa numele scriptului pentru run_all()
for i, step in enumerate(STEPS):
    cmd = [sys.executable, step, *(extra if i == 0 else [])]   # optiuni pentru run_all
    print(f"\n== {step}", flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(f"Stopped: {step} program broke (cod {r.returncode}).")

print("\nDone, results saved in /results.csv, results/tables/, results/figures/, results/logs/.")