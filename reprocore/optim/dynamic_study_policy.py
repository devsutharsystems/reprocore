"""The source-bound Task 025B execution amendment and effective limits."""

import json
import math

from .dynamic_checkpoint import _json_bytes, record_sha256

POLICY_SOURCE = "configs/task025_execution_resource_amendment_v1.json"
POLICY_RATIONALE = "docs/task025_runtime_amendment_decision.md"
POLICY_SHA256 = "e15dc6b02cc157c704a819e2e39fda71a6427cd09ec66e308962addcc4105a50"


def _approved_limits(config, policy):
    if record_sha256(policy) != POLICY_SHA256:
        raise ValueError("execution policy differs from the approved amendment")
    original = {
        "wall_seconds": policy["previous_wall_seconds"],
        "rss_bytes": policy["rss_bytes"],
        "artifact_bytes": policy["artifact_bytes"],
    }
    if (
        _json_bytes(config.get("limits")) != _json_bytes(original)
        or config.get("protocol_sha256") != policy["protocol"]["sha256"]
        or any(
            _json_bytes(config.get("preflight", {}).get(key))
            != _json_bytes(policy[key])
            for key in ("safety_multiplier", "fixed_overhead_seconds")
        )
    ):
        raise ValueError("execution policy does not match the original frozen protocol")
    return {**original, "wall_seconds": policy["approved_wall_seconds"]}


def load_execution_fields(root, config):
    """Read the canonical, hash-pinned amendment for inclusion in the freeze."""
    raw = (root / POLICY_SOURCE).read_bytes()
    policy = json.loads(raw)
    if raw != _json_bytes(policy):
        raise ValueError("execution policy file is not canonical JSON")
    return {
        "execution_policy": policy,
        "execution_policy_sha256": POLICY_SHA256,
        "effective_limits": _approved_limits(config, policy),
    }


def execution_binding(bundle):
    """Derive the only accepted limits and their policy identity from a sealed bundle."""
    if bundle.get("execution_policy_sha256") != POLICY_SHA256:
        raise ValueError("missing or incorrect execution policy SHA-256")
    limits = _approved_limits(bundle["config"], bundle.get("execution_policy"))
    if _json_bytes(bundle.get("effective_limits")) != _json_bytes(limits):
        raise ValueError("effective execution limits disagree with the sealed policy")
    return {"execution_policy_sha256": POLICY_SHA256, "limits": limits}


def execution_deadline(started, limits, warm_elapsed=0):
    """Charge completed warm work to the same aggregate ceiling."""
    if (
        type(started) not in {int, float}
        or not math.isfinite(started)
        or type(warm_elapsed) not in {int, float}
        or not 0 <= warm_elapsed < limits["wall_seconds"]
    ):
        raise ValueError("invalid aggregate execution clock")
    return started + (limits["wall_seconds"] - warm_elapsed)
