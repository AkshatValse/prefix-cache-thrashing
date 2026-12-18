#!/usr/bin/env python3
"""Check a deployed copy of the repository against its MANIFEST.sha256 (no git needed). Standard library only (Python 3.9+).

    python3 verify_tree.py REPO_DIR [--manifest FILE] [--out FILE] [--expect-manifest-sha256 H]

The manifest is written on the PC by slurm/delta/make_tree_manifest.sh (and by deploy_repo.sh) from the bytes of the git archive of a
commit: one line per file, "<sha256 as 64 lower-case hex digits><two blanks><path relative to the top>", sorted by path as bytes (the
C locale). It does not list COMMIT, MANIFEST.sha256 or anything under logs/. This tool recomputes the sha256 of every listed file and
reports
  MISSING  a listed file that is not there (or is not a regular file),
  CHANGED  a listed file whose bytes differ,
  EXTRA    a file (or symbolic link) in the copy that the manifest does not list.
It ignores: the top-level files COMMIT and MANIFEST.sha256, everything under the top-level folder logs/, and any folder named
__pycache__ (anywhere). Empty folders are not files and are not reported.

Output (stdout, and the file given with --out, written as tree_check.txt of a job): lines of key=value first, then detail lines:
  tree_check/1
  repo=<REPO_DIR>
  manifest=<manifest path>
  manifest_sha256=<sha256 of the manifest file>
  files_listed=N  files_ok=N  missing=N  changed=N  extra=N
  [manifest_sha256_expected=H  manifest_sha256_match=true|false]      (only with --expect-manifest-sha256)
  result=ok|failed
  MISSING <path> / CHANGED <path> / EXTRA <path>      (one per line, sorted; at most 200 of each kind, then "... and N more")
Exit status: 0 result=ok; 1 result=failed (a difference); 2 the manifest cannot be read or is malformed (no result line is written
then; the message is on stderr).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

RE_LINE = re.compile(r"^([0-9a-f]{64})  (.+)$")
TOP_IGNORED_FILES = ("COMMIT", "MANIFEST.sha256")
TOP_IGNORED_DIRS = ("logs",)
DETAIL_CAP = 200


class ManifestError(Exception):
    pass


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(path: str) -> Tuple[Dict[str, str], str]:
    """The manifest as {path: sha256} and the sha256 of the manifest file. Raises ManifestError when it is not in the format."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        raise ManifestError("cannot read the manifest %s: %s" % (path, e))
    if b"\r" in data:
        raise ManifestError("%s contains a carriage return (line ends must be LF)" % path)
    if data and not data.endswith(b"\n"):
        raise ManifestError("%s does not end with a line feed" % path)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ManifestError("%s is not valid UTF-8" % path)
    entries: Dict[str, str] = {}
    prev: Optional[bytes] = None
    for n, line in enumerate(text.split("\n")[:-1] if text else [], 1):
        m = RE_LINE.match(line)
        if not m:
            raise ManifestError("%s line %d is not '<64 hex digits><two blanks><path>': %r" % (path, n, line[:80]))
        rel = m.group(2)
        parts = rel.split("/")
        if rel.startswith("/") or "" in parts or "." in parts or ".." in parts or "\\" in rel:
            raise ManifestError("%s line %d: the path %r is not a clean relative path" % (path, n, rel))
        key = rel.encode("utf-8")
        if prev is not None and key <= prev:
            raise ManifestError("%s line %d: %r is not after the line before it (the manifest must be sorted by path as bytes, no repeats)" % (path, n, rel))
        prev = key
        entries[rel] = m.group(1)
    if not entries:
        raise ManifestError("%s lists no file" % path)
    return entries, hashlib.sha256(data).hexdigest()


def walk_files(top: str) -> List[str]:
    """Every file and symbolic link of the copy as a '/'-path relative to its top, minus what is ignored."""
    out: List[str] = []
    for root, dirs, files in os.walk(top, followlinks=False):
        rel_root = os.path.relpath(root, top).replace(os.sep, "/")
        rel_root = "" if rel_root == "." else rel_root
        keep = []
        for d in dirs:
            if d == "__pycache__" or (rel_root == "" and d in TOP_IGNORED_DIRS):
                continue
            if os.path.islink(os.path.join(root, d)):   # a link to a folder is a file-like entry of the copy
                out.append((rel_root + "/" if rel_root else "") + d)
                continue
            keep.append(d)
        dirs[:] = keep
        for fn in files:
            rel = (rel_root + "/" if rel_root else "") + fn
            if rel_root == "" and fn in TOP_IGNORED_FILES:
                continue
            out.append(rel)
    return sorted(out, key=lambda s: s.encode("utf-8"))


def verify(repo: str, manifest_path: str) -> Dict[str, object]:
    entries, msha = read_manifest(manifest_path)
    present = walk_files(repo)
    present_set = set(present)
    missing: List[str] = []
    changed: List[str] = []
    ok = 0
    for rel, want in entries.items():
        p = os.path.join(repo, *rel.split("/"))
        if rel not in present_set or os.path.islink(p) or not os.path.isfile(p):
            if os.path.lexists(p) and (os.path.islink(p) or not os.path.isfile(p)):
                changed.append(rel)     # there, but not a regular file
            else:
                missing.append(rel)
            continue
        try:
            got = sha256_file(p)
        except OSError:
            missing.append(rel)
            continue
        if got == want:
            ok += 1
        else:
            changed.append(rel)
    extra = [r for r in present if r not in entries]
    return {"manifest_sha256": msha, "files_listed": len(entries), "files_ok": ok, "missing": sorted(missing),
            "changed": sorted(changed), "extra": extra}


def render(repo: str, manifest_path: str, res: Dict[str, object], expect: Optional[str]) -> Tuple[str, bool]:
    miss, chg, ext = res["missing"], res["changed"], res["extra"]
    match = None if expect is None else (res["manifest_sha256"] == expect)
    good = not miss and not chg and not ext and match is not False
    lines = ["tree_check/1", "repo=%s" % repo, "manifest=%s" % manifest_path, "manifest_sha256=%s" % res["manifest_sha256"],
             "files_listed=%d files_ok=%d missing=%d changed=%d extra=%d" % (res["files_listed"], res["files_ok"], len(miss), len(chg), len(ext))]
    if expect is not None:
        lines += ["manifest_sha256_expected=%s" % expect, "manifest_sha256_match=%s" % str(bool(match)).lower()]
    lines.append("result=%s" % ("ok" if good else "failed"))
    for tag, items in (("MISSING", miss), ("CHANGED", chg), ("EXTRA", ext)):
        for r in items[:DETAIL_CAP]:
            lines.append("%s %s" % (tag, r))
        if len(items) > DETAIL_CAP:
            lines.append("%s ... and %d more" % (tag, len(items) - DETAIL_CAP))
    return "\n".join(lines) + "\n", good


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", metavar="REPO_DIR")
    ap.add_argument("--manifest", default=None, help="default: REPO_DIR/MANIFEST.sha256")
    ap.add_argument("--out", default=None, help="also write the report here (tree_check.txt)")
    ap.add_argument("--expect-manifest-sha256", default=None, help="the manifest file's own sha256 (TREE_SHA256); a difference fails the check")
    a = ap.parse_args(argv)
    mpath = a.manifest or os.path.join(a.repo, "MANIFEST.sha256")
    if not os.path.isdir(a.repo):
        print("verify_tree: %s is not a folder" % a.repo, file=sys.stderr)
        return 2
    try:
        res = verify(a.repo, mpath)
    except ManifestError as e:
        print("verify_tree: %s" % e, file=sys.stderr)
        return 2
    text, good = render(a.repo, mpath, res, a.expect_manifest_sha256)
    sys.stdout.write(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
