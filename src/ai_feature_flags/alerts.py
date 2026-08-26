"""Slack alerting for rollout transitions.

urllib from the standard library — one POST does not justify a HTTP client in the
runtime image. The webhook URL is a credential and is never logged or written into a
report; anyone holding it can post into the channel as this integration.

A rollback alert carries the numbers that caused it. "Rolled back automatically" with
no evidence attached trains people to ignore the channel.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from ai_feature_flags.rollout import RolloutDecision

EMOJI = {"advance": ":arrow_up:", "complete": ":white_check_mark:",
         "rollback": ":rotating_light:", "blocked": ":no_entry:", "hold": ":hourglass:"}


def build_payload(decision: RolloutDecision) -> dict:
    flag = decision.flag
    verdict = decision.verdict
    lines = [f"*Flag:* `{flag.name}`   *state:* {flag.state}   *traffic:* {flag.percentage:g}%"]
    if verdict:
        lines.append(
            f"*Baseline:* {verdict.baseline_rate:.1%} (n={verdict.n_baseline})   "
            f"*Variant:* {verdict.variant_rate:.1%} (n={verdict.n_variant})"
        )
        lines.append(
            f"*Difference:* {verdict.difference:+.1%}   "
            f"*lower bound:* {verdict.lower_bound:+.1%} vs margin −{verdict.margin:.0%}"
        )
    if flag.burned:
        lines.append(":warning: *Burned* — automatic advance is disabled until a human clears it.")

    return {
        "text": f"{decision.action.upper()}: {flag.name} — {decision.reason[:140]}",
        "blocks": [
            {"type": "section", "text": {"type": "mrkdwn",
                "text": f"{EMOJI.get(decision.action, '')} *{decision.action.upper()}* — `{flag.name}`"}},
            {"type": "section", "text": {"type": "mrkdwn", "text": "\n".join(lines)}},
            {"type": "context", "elements": [{"type": "mrkdwn", "text": decision.reason}]},
        ],
    }


def send(decision: RolloutDecision) -> bool:
    """Post a transition. Returns False when no webhook is configured.

    Never raises: an alerting failure must not become a rollout failure.
    """
    webhook = os.environ.get("SLACK_WEBHOOK_URL")
    if not webhook:
        return False
    request = urllib.request.Request(
        webhook, data=json.dumps(build_payload(decision)).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return 200 <= response.status < 300
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        print(f"[slack] delivery failed: {type(exc).__name__}")  # deliberately no URL
        return False
