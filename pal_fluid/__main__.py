"""Run an active learning demonstration with synthetic labels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .report import write_report
from .workflow import run


def _coordinate(pool, args):
    if args.out.exists():
        raise FileExistsError(f"Choose a new --out directory. {args.out} already exists.")
    result = run(pool, seed=args.seed, rounds=args.rounds)
    write_report(result, args.out)
    print("Synthetic labels only. No CFD solver was invoked.")
    for batch in result["rounds"]:
        chosen = sum(c["label"] is not None for c in batch["candidates"])
        print(f"Round {batch['round']:2d}   {chosen}/{len(batch['candidates'])} selected"
              f"   training set {batch['train_before']} -> {batch['train_after']}")
    print(f"Open {args.out / 'index.html'} in a browser.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, default=Path("run"), help="New output directory")
    parser.add_argument("--rounds", type=int, default=4, help="Number of rounds, 1 to 30")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--mpi", action="store_true", help="Distribute label requests via MPI")
    args = parser.parse_args()
    if not 1 <= args.rounds <= 30 or not 0 <= args.seed < 2**32:
        parser.error("Use 1 to 30 rounds and a seed in [0, 2^32).")
    try:
        if args.mpi:
            try:
                from mpi4py import MPI
                from mpi4py.futures import MPICommExecutor
            except (ImportError, RuntimeError) as error:
                parser.error(f"An MPI runtime and mpi4py are required for --mpi. {error}")
            if MPI.COMM_WORLD.Get_size() < 2:
                parser.error("Use mpiexec with at least two ranks for --mpi.")
            with MPICommExecutor(MPI.COMM_WORLD, root=0) as pool:
                if pool is not None:
                    _coordinate(pool, args)
        else:
            with ThreadPoolExecutor(max_workers=2) as pool:
                _coordinate(pool, args)
    except OSError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
