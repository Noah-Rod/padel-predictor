"""Padel Predictor: a live ML system that predicts professional padel match outcomes."""

from __future__ import annotations

import os

__version__ = "0.1.0"


def build_info() -> dict[str, str]:
    """Which code is running: the package version and the commit it was built from.

    The Docker image bakes the commit in as ``PADEL_GIT_SHA`` (a build argument
    set by the deploy workflow), so the API's ``/health`` and the front end can
    say which build is deployed next to which model version it serves. Outside
    the image the variable is unset and the commit reads ``unknown``.
    """
    sha = os.getenv("PADEL_GIT_SHA", "").strip() or "unknown"
    return {"version": __version__, "git_sha": sha, "git_sha_short": sha[:7]}
