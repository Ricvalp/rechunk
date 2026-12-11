"""Generate and physically audit exploratory Push-T corrective chunks with frozen world models."""

import argparse

from rechunk.single_trajectory.ivp_explore import run
from rechunk.single_trajectory.ivp_playground import add_solve_arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_solve_arguments(parser)
    # Keep the original raw-solve command reproducible.
    parser.set_defaults(model="both", t=10, h=20, dx=3.0, dy=0.0)
    print(run(parser.parse_args()))


if __name__ == "__main__":
    main()
