"""Command line entry point."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone

from ai_feature_flags import rollout, simulate
from ai_feature_flags.canary import GateConfig, evaluate_gate, required_n_noninferiority
from ai_feature_flags.feasibility import assess
from ai_feature_flags.models import Flag, QualityConfig, Stage
from ai_feature_flags.quality import QualityTracker
from ai_feature_flags.store import DEFAULT_DB, FlagStore

DEMO_SCHEDULE = [
    Stage(percentage=10, min_hours=2, segment="internal"),
    Stage(percentage=25, min_hours=6, segment="beta"),
    Stage(percentage=50, min_hours=12),
    Stage(percentage=100, min_hours=0),
]


def cmd_new(a: argparse.Namespace) -> int:
    with FlagStore(a.db) as store:
        if store.get_flag(a.name):
            print(f"[error] flag {a.name!r} already exists", file=sys.stderr)
            return 2
        flag = Flag(name=a.name, description=a.description,
                    quality=QualityConfig(margin=a.margin, min_n_per_arm=a.min_n))
        store.save_flag(flag)
    print(f"created {a.name}  margin={a.margin:.0%}  rollback margin={flag.quality.margin/2:.1%}")
    print("Run `aiflags check` before starting it — a schedule that cannot gate is worth")
    print("changing while it is still a document.")
    return 0


def cmd_list(a: argparse.Namespace) -> int:
    with FlagStore(a.db) as store:
        flags = store.list_flags()
    if not flags:
        print("no flags")
        return 0
    print(f"{'name':<22}{'state':<14}{'traffic':>9}{'stage':>8}{'rollbacks':>11}  notes")
    for f in flags:
        note = "BURNED — needs a human" if f.burned else ""
        print(f"{f.name:<22}{f.state:<14}{f.percentage:>8.1f}%{f.stage_index + 1:>8}"
              f"{f.rollback_count:>11}  {note}")
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    """Can this schedule actually gate on quality at your traffic?"""
    with FlagStore(a.db) as store:
        flag = store.get_flag(a.name) if a.name else None
    flag = flag or Flag(name="(default schedule)",
                        quality=QualityConfig(margin=a.margin, min_n_per_arm=a.min_n))

    report = assess(flag, requests_per_hour=a.rph, eligible_share=a.eligible)
    print(f"{flag.name}  —  {a.rph:,.0f} requests/hour, {a.eligible:.0%} pass targeting, "
          f"margin {flag.quality.margin:.0%}, minimum {flag.quality.min_n_per_arm}/arm\n")
    for s in report.stages:
        mark = "ok   " if s.feasible else "STALL"
        print(f"  {mark} stage {s.index + 1}: {s.stage.percentage:>5g}% for {s.stage.min_hours:>4g}h "
              f"-> ~{s.variant_observations:>8.0f} variant observations")
        if not s.feasible:
            print(f"         {s.note}")
    print(f"\n  {report.powered_n} per arm is what a {flag.quality.margin:.0%} margin needs at 80% power.")
    if report.all_feasible:
        print("  Every stage can gather enough evidence to gate. Safe to start.")
        return 0
    print(f"\n  {len(report.blocking)} stage(s) will hold indefinitely at this traffic. Raise their")
    print("  percentages, lengthen them, or widen the margin — before someone concludes the")
    print("  gate is broken and turns it off.")
    return 1


def cmd_gate(a: argparse.Namespace) -> int:
    """Evaluate the gate on numbers you supply — the argument, in one command."""
    cfg = GateConfig(margin=a.margin, min_n_per_arm=a.min_n)
    print(f"margin {a.margin:.0%}   rollback margin {cfg.rollback_margin:.1%}   "
          f"minimum {a.min_n}/arm\n")
    print(f"{'n/arm':>8}{'decision':>20}{'lower bound':>14}{'naive test says':>18}")
    for n in a.sizes:
        b = int(n * a.baseline)
        v = int(n * a.variant)
        verdict = evaluate_gate(b, n, v, n, cfg)
        print(f"{n:>8}{verdict.decision:>20}{verdict.lower_bound:>+13.1%}"
              f"{'ADVANCE' if verdict.naive_would_advance else 'hold':>18}")
    print(f"\nbaseline {a.baseline:.0%} vs variant {a.variant:.0%}.")
    print(f"{required_n_noninferiority(a.baseline, a.margin)} per arm is needed to establish")
    print("non-inferiority at this margin. Below that, 'no significant difference' means")
    print("'we did not look hard enough', which is not a reason to expose more users.")
    return 0


def cmd_demo(a: argparse.Namespace) -> int:
    start = datetime(2026, 8, 26, 9, 0, tzinfo=timezone.utc)
    flag = rollout.start(
        Flag(name=a.name, schedule=list(DEMO_SCHEDULE),
             quality=QualityConfig(margin=a.margin, min_n_per_arm=a.min_n, cooldown_hours=6)),
        now=start,
    )
    print(f"baseline quality {a.baseline:.0%}, variant {a.variant:.0%}"
          + (f" (degrading to {a.degrade_to:.0%} at tick {a.degrade_at})" if a.degrade_to else "")
          + f"  —  margin {a.margin:.0%}\n")

    result = simulate.run(
        flag, QualityTracker(), a.baseline, a.variant,
        requests_per_tick=a.traffic, ticks=a.ticks, start=start,
        degrade_at_tick=a.degrade_at, variant_quality_after=a.degrade_to,
    )
    for tick in result.ticks:
        print(f"  {tick.at:%m-%d %H:%M}  stage {tick.stage + 1}  {tick.percentage:>5.1f}%  "
              f"{tick.action:<9} {tick.reason[:82]}")
    print(f"\n  final state: {result.final_state}   served: {result.served:,}   "
          f"rollbacks: {result.rollbacks}   burned: {result.burned}")
    return 0


def cmd_history(a: argparse.Namespace) -> int:
    with FlagStore(a.db) as store:
        rows = store.rollout_history(a.name, limit=a.limit)
    if not rows:
        print("no rollout history")
        return 0
    for r in rows:
        print(f"{r['at'][:19]}  {r['flag_name']:<20}{r['action']:<10}"
              f"stage {r['from_stage']}->{r['to_stage']}  {r['actor']:<8}{r['reason'][:70]}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aiflags", description="Feature flags for AI features.")
    p.add_argument("--db", default=DEFAULT_DB)
    sub = p.add_subparsers(dest="cmd", required=True)

    n = sub.add_parser("new", help="create a flag")
    n.add_argument("name"); n.add_argument("--description", default="")
    n.add_argument("--margin", type=float, default=0.03)
    n.add_argument("--min-n", type=int, default=150)
    n.set_defaults(func=cmd_new)

    ls = sub.add_parser("list"); ls.set_defaults(func=cmd_list)

    c = sub.add_parser("check", help="can this schedule gate at your traffic?")
    c.add_argument("--name"); c.add_argument("--rph", type=float, default=4200,
                                             help="requests per hour (default 100k/day)")
    c.add_argument("--eligible", type=float, default=0.35,
                   help="fraction passing targeting before the percentage applies")
    c.add_argument("--margin", type=float, default=0.03)
    c.add_argument("--min-n", type=int, default=150)
    c.set_defaults(func=cmd_check)

    g = sub.add_parser("gate", help="the non-inferiority gate vs a significance test")
    g.add_argument("--baseline", type=float, default=0.80)
    g.add_argument("--variant", type=float, default=0.80)
    g.add_argument("--margin", type=float, default=0.03)
    g.add_argument("--min-n", type=int, default=150)
    g.add_argument("--sizes", type=int, nargs="+", default=[50, 150, 400, 1000, 3000, 8000])
    g.set_defaults(func=cmd_gate)

    d = sub.add_parser("demo", help="drive a rollout against a known ground truth")
    d.add_argument("--name", default="summariser")
    d.add_argument("--baseline", type=float, default=0.80)
    d.add_argument("--variant", type=float, default=0.81)
    d.add_argument("--degrade-at", type=int); d.add_argument("--degrade-to", type=float)
    d.add_argument("--margin", type=float, default=0.03)
    d.add_argument("--min-n", type=int, default=150)
    d.add_argument("--traffic", type=int, default=3000)
    d.add_argument("--ticks", type=int, default=24)
    d.set_defaults(func=cmd_demo)

    h = sub.add_parser("history"); h.add_argument("--name"); h.add_argument("--limit", type=int, default=30)
    h.set_defaults(func=cmd_history)
    return p


def main() -> int:
    args = build_parser().parse_args()
    try:
        return int(args.func(args))
    except (ValueError, RuntimeError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
