"""Study 2 (KU Leuven replication). Usage: python src/run_study2.py
Set KUL_DIR to the unzipped 'dataset' folder of the KU Leuven dataset (default ./data_kul/dataset) and
KUL_OUT_DIR for outputs (default ./results_kul). Typical run time on a two-core CPU: about 1 hour, most of it for the structureless references."""
import subprocess, sys, time, os
here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.environ.get("KUL_OUT_DIR", os.path.join(here, "..", "results_kul"))
steps = [
    ("Build engagement features (KU Leuven)", ["prep_kul.py"], 1),
    ("Stage 1: profiles for every pipeline and cohort", ["stage1.py"], 1),
    ("Stage 2: seed and bootstrap stability", ["stage2.py"], 2),
    ("Stage 3: transfer, criterion and targeting (consecutive pairs)", ["stage3.py", "consec"], 1),
    ("Stage 3: 10% support budget", ["stage3.py", "consec"], 1, {"BUDGET": "0.10"}),
    ("Stage 3: 30% support budget", ["stage3.py", "consec"], 1, {"BUDGET": "0.30"}),
    ("Stage 3: sensitivity (two-year pairs)", ["stage3.py", "forward"], 1),
    ("Stage 4: structureless references (Gaussian Q=20, Gaussian copula Q=100)", ["stage4.py"], 50),
    ("Statistics for Section 5 and Table 9", ["analyze_kul.py"], 1),
    ("Sensitivity: sample-size-matched replicability", ["stage5_matched.py"], 2),
    ("Sensitivity: alternative structureless references", ["stage4b.py"], 5),
    ("Sensitivity: full-pipeline copula reference (W = 28)", ["stage4c.py"], 10),
    ("Appendix A: statistics", ["analyze_appendix.py"], 1),
]
total = sum(s[2] for s in steps); done = 0; t0 = time.time()
for i, step in enumerate(steps, 1):
    name, args, est = step[:3]; extra = step[3] if len(step) > 3 else {}
    print(f"\n[{i}/{len(steps)}] {name}  (about {est} min; estimated {total - done} min left)", flush=True)
    env = dict(os.environ, OUT_DIR=out_dir, BUDGET="0.20"); env.update(extra)
    r = subprocess.run([sys.executable, os.path.join(here, args[0])] + args[1:], cwd=here, env=env)
    if r.returncode != 0:
        print(f"Step failed: {name}"); sys.exit(r.returncode)
    done += est
print(f"\nFinished in {(time.time() - t0) / 60:.1f} min. Results: {os.path.join(out_dir, 'results_kul.json')}")
