"""The project's paths (scripts/paths.sh) in Python, so scripts run without sourcing it first.

The layout is defined once, in scripts/paths.sh: when it was not sourced ($ONBOARD_VLM_OUT unset), it is sourced in a
subshell and its variables are read back."""

from __future__ import annotations

import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def project_env() -> dict[str, str]:
    """``os.environ`` with the variables of scripts/paths.sh ($ONBOARD_VLM_OUT, $HF_HOME, ...)."""
    if os.environ.get("ONBOARD_VLM_OUT"):
        return dict(os.environ)
    sh = os.path.join(ROOT, "scripts", "paths.sh")
    r = subprocess.run(["bash", "-c", 'source "$1" >/dev/null 2>&1; env -0', "paths", sh], capture_output=True, check=True)
    return dict(kv.split("=", 1) for kv in r.stdout.decode().split("\0") if "=" in kv)
