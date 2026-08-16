"""Runs the sweep.py axes in PLAN one after another, skipping any that already have a CSV so an interrupted batch can be restarted.

    python train/run_sweeps.py --dry-run
    python train/run_sweeps.py --seeds 5 --timesteps 2000000
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SWEEP = Path(__file__).resolve().parent / "sweep.py"

# The axes used in the report.
PLAN = [
    {"axis": "n_sec",    "values": "8,16,32",        "note": "eye resolution"},
    {"axis": "sigma_of", "values": "0,0.1,0.3",      "note": "flow noise robustness"},
    {"axis": "ent_coef", "values": "0.0,0.005,0.01", "note": "exploration"},
]


def build_cmd(entry, args):
    axis = entry["axis"]
    rand = entry.get("rand", args.rand_layout)
    cmd = [sys.executable, str(SWEEP),
           "--axis", axis,
           "--values", entry["values"],
           "--seeds", str(args.seeds),
           "--timesteps", str(args.timesteps),
           "--episodes", str(args.episodes),
           "--n-envs", str(args.n_envs)]
    if rand:
        cmd.append("--rand-layout")
    # an entry can null out n_obstacles if it sweeps that axis itself
    if "n_obstacles" in entry:
        if entry["n_obstacles"] is not None:
            cmd += ["--n-obstacles", str(entry["n_obstacles"])]
    else:
        cmd += ["--n-obstacles", str(args.n_obstacles)]
    return cmd


def n_trainings(entry, seeds):
    return len(entry["values"].split(",")) * seeds


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--timesteps", type=int, default=2_000_000)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--n-obstacles", type=int, default=2)
    p.add_argument("--rand-layout", action="store_true", default=True)
    p.add_argument("--fixed-layout", dest="rand_layout", action="store_false")
    p.add_argument("--only", type=str, help="comma separated subset of axes")
    p.add_argument("--force", action="store_true", help="re-run sweeps that already have a CSV")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    plan = PLAN
    if args.only:
        wanted = {a.strip() for a in args.only.split(",")}
        plan = [e for e in PLAN if e["axis"] in wanted]
        missing = wanted - {e["axis"] for e in plan}
        if missing:
            p.error(f"unknown axis/axes in --only: {sorted(missing)}")

    figdir = ROOT / "results" / "figures"
    logdir = ROOT / "results" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)

    total_trainings = sum(n_trainings(e, args.seeds) for e in plan)
    total_steps = total_trainings * args.timesteps
    print(f"Batch of {len(plan)} sweep(s), {args.seeds} seed(s) x {args.timesteps:,} steps each")
    print(f"  -> {total_trainings} trainings, {total_steps:,} total env-steps\n")
    for e in plan:
        csv_exists = (figdir / f"sweep_{e['axis']}.csv").exists()
        tag = " [done, will skip]" if csv_exists and not args.force else ""
        print(f"  {e['axis']:<14} values={e['values']:<12} "
              f"({n_trainings(e, args.seeds)} trainings){tag}   # {e['note']}")
    print()

    if args.dry_run:
        print("Dry run, nothing executed. Drop --dry-run to launch.")
        return

    results = []
    for e in plan:
        axis = e["axis"]
        if (figdir / f"sweep_{axis}.csv").exists() and not args.force:
            print(f"== skip {axis} (CSV exists; --force to re-run)")
            results.append((axis, "skipped", 0.0))
            continue
        cmd = build_cmd(e, args)
        logpath = logdir / f"sweep_{axis}.log"
        print(f"== run {axis}: {' '.join(cmd)}\n   logging -> {logpath}")
        t0 = time.time()
        with open(logpath, "w") as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                sys.stdout.write(line)
                log.write(line)
            proc.wait()
        dt = time.time() - t0
        status = "ok" if proc.returncode == 0 else f"FAILED(rc={proc.returncode})"
        results.append((axis, status, dt))
        print(f"== {axis}: {status} in {dt/60:.1f} min\n")

    print("Summary")
    for axis, status, dt in results:
        print(f"  {axis:<14} {status:<16} {dt/60:6.1f} min")
    if any(s.startswith("FAILED") for _, s, _ in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
