"""Run the complete analysis in order. Usage: python src/run_all.py
Set OULAD_DIR to the folder with the OULAD CSV files (default: ./data) and OUT_DIR for outputs (default: ./results).
Typical run time on a two-core CPU: about 9 hours, most of it for the structureless references and simulations."""
import subprocess, sys, time, os
here = os.path.dirname(os.path.abspath(__file__))
steps = [
    ("Build engagement features", ["prep.py"], 1),
    ("Stage 1: profiles for every pipeline and cohort", ["stage1.py"], 6),
    ("Stage 2: seed and bootstrap stability", ["stage2.py"], 12),
    ("Stage 3: transfer, criterion, targeting, equity (consecutive pairs)", ["stage3.py", "consec"], 1),
    ("Stage 3: 10% support budget", ["stage3.py", "consec"], 1, {"BUDGET": "0.10"}),
    ("Stage 3: 30% support budget", ["stage3.py", "consec"], 1, {"BUDGET": "0.30"}),
    ("Stage 3: sensitivity (non-consecutive pairs)", ["stage3.py", "forward"], 1),
    ("Stage 3: sensitivity (cross-module pairs)", ["stage3.py", "cross"], 2),
    ("Stage 4: structureless references (Gaussian Q=20, Gaussian copula Q=100)", ["stage4.py"], 240),
    ("Positive control with simulated groups", ["sim_control.py"], 10),
    ("Tables and statistics", ["analyze.py"], 1),
    ("Budget sensitivity", ["budget_sens.py"], 1),
    ("Figures 2-4", ["figs.py"], 1),
    ("Figure 1", ["fig1_design.py"], 1),
    ("Sensitivity: sample-size-matched replicability", ["stage5_matched.py"], 5),
    ("Sensitivity: repeat registrations", ["stage3_overlap.py"], 3),
    ("Sensitivity: alternative structureless references", ["stage4b.py"], 45),
    ("Sensitivity: full-pipeline copula reference (W = 28)", ["stage4c.py"], 100),
    ("Sensitivity: extended positive control", ["sim_control2.py"], 100),
    ("Appendix A: statistics", ["analyze_appendix.py"], 3),
]
total = sum(s[2] for s in steps); done = 0; t0 = time.time()
for i, step in enumerate(steps, 1):
    name, args, est = step[:3]; extra = step[3] if len(step) > 3 else {}
    print(f"\n[{i}/{len(steps)}] {name}  (about {est} min; estimated {total - done} min left)", flush=True)
    env = dict(os.environ, BUDGET="0.20"); env.update(extra)
    r = subprocess.run([sys.executable, os.path.join(here, args[0])] + args[1:], cwd=here, env=env)
    if r.returncode != 0:
        print(f"Step failed: {name}"); sys.exit(r.returncode)
    done += est
print(f"\nFinished in {(time.time() - t0) / 60:.1f} min. Results: results/results.json; figures: results/figures/")
