"""A clean throwaway checkout of this work tree for the tests that run the registration check or the job glue against "the
harness checkout" (decision 6 of P2_DECISIONS_2026-11-13; registration note Sec. 4 point 18).

The check refuses a checkout with edited tracked files, so a test that pointed it at the developer's own work tree would pass or
fail with whatever the developer has not yet committed. :func:`make_checkout` instead builds a small repository in a directory
the caller gives: it copies the tracked files of the work tree as they are on disk now (so a test still exercises an edit that
is not yet committed), leaves out ``results/``, the papers, the figures, the notes and the tests (about 14,500 files, none of
which a job reads), and commits them in a fresh repository with ``core.autocrlf`` false. The new repository's HEAD is not the
work tree's HEAD; a test that needs the harness commit reads it from the checkout.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

SKIP_TOP = ("results", "paper", "paper_icml", "figures", "notes", "prereg", "provenance", "tests", ".claude")
GIT_ENV = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.invalid"}


def _git(d: Path, *a: str, stdin: bytes = b"") -> bytes:
    r = subprocess.run(["git", "-C", str(d), "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false", *a], input=stdin,
                       capture_output=True, env={**os.environ, **GIT_ENV})
    assert r.returncode == 0, (a, r.stderr)
    return r.stdout


def make_checkout(worktree: Path, dest: Path) -> Path:
    """Build the clean checkout of ``worktree`` in the new directory ``dest`` and return ``dest``."""
    names = _git(worktree, "ls-files", "-z").split(b"\0")
    dest.mkdir(parents=True)
    for raw in names:
        if not raw:
            continue
        rel = raw.decode("utf-8")
        if rel.split("/", 1)[0] in SKIP_TOP:
            continue
        src = worktree / rel
        if not src.is_file():                       # a tracked file the developer deleted
            continue
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest / rel)            # bytes as on disk, no line-end conversion
    _git(dest, "init", "-q")
    _git(dest, "add", "-A")
    _git(dest, "commit", "-q", "-m", "throwaway checkout of the harness work tree")
    assert _git(dest, "status", "--porcelain", "--untracked-files=no") == b""
    return dest
