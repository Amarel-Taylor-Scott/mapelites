"""mapelites command-line interface.

``mapelites demo`` runs the honest validation — MAP-Elites getting both coverage
and quality, versus random search (coverage, no quality) and a hill-climber
(quality, one cell) — and self-checks.
"""

import argparse
import sys

from .validate import run_scenarios


def cmd_demo(args, out=sys.stdout):
    out.write("mapelites demo — illuminate the space, don't just optimize it\n\n")
    r = run_scenarios()
    me, rs, hc = r["map_elites"], r["random"], r["hill_climb"]
    out.write("Sphere domain, %d behavior cells (optimum fitness 0 in every cell):\n\n"
              % me["n_cells"])
    out.write("  method        coverage   mean fitness   what you get\n")
    out.write("  " + "-" * 62 + "\n")
    out.write("  MAP-Elites    %6.2f     %8.3f     diversity AND quality\n"
              % (me["coverage"], me["mean_fitness"]))
    out.write("  random search %6.2f     %8.3f     diversity, no quality\n"
              % (rs["coverage"], rs["mean_fitness"]))
    out.write("  hill-climber   %5.2f     %8.3f     quality, ONE cell\n"
              % (hc["cells_covered"] / me["n_cells"], hc["fitness"]))
    out.write("\n  Archive is elitist: coverage monotone=%s, QD-score monotone=%s\n"
              % (r["monotone"]["coverage"], r["monotone"]["qd_score"]))

    out.write("\n  Controls:\n")
    for name, ok in r["controls"].items():
        out.write("    [%s] %s\n" % ("PASS" if ok else "FAIL", name))
    out.write("\n  %s\n" % ("ALL CONTROLS PASS" if r["all_pass"] else "SOME CONTROLS FAILED"))
    return 0 if r["all_pass"] else 1


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="mapelites",
        description="MAP-Elites quality-diversity search.")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("demo", help="run the honest validation and self-check")
    args = p.parse_args(argv)
    if args.cmd == "demo":
        return cmd_demo(args)
    p.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
