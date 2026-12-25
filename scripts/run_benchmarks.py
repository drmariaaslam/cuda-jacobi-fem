#!/usr/bin/env python3
"""Run a solver over several meshes, thread counts and solver ids; results go to one CSV.

Example:
    python3 scripts/run_benchmarks.py --variant cyclic --meshes sq \
        --threads 1 4 --solvers 0 1 2 7 --repeat 3 -o results.csv
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", default="cyclic", choices=["cyclic", "block", "nochunk"])
    p.add_argument("--meshes", nargs="+", default=["sq"], help="names in meshes/ or paths")
    p.add_argument("--threads", nargs="+", type=int, default=[4])
    p.add_argument("--solvers", nargs="+", type=int, default=[0, 1])
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("-o", "--output", default="results.csv")
    args = p.parse_args()

    exe = ROOT / "bin" / f"jacobi_{args.variant}"
    if not exe.exists():
        sys.exit(f"{exe} not found; run `make` first")

    for mesh in args.meshes:
        path = Path(mesh) if Path(mesh).suffix == ".msh" else ROOT / "meshes" / f"{mesh}.msh"
        for solver in args.solvers:
            for t in args.threads:
                for r in range(args.repeat):
                    cmd = [str(exe), "-f", str(path), "-t", str(t), "-s", str(solver), "-o", args.output]
                    print(f"[{r + 1}/{args.repeat}]", " ".join(cmd), flush=True)
                    rc = subprocess.run(cmd).returncode
                    if rc != 0:
                        print(f"  exit code {rc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
