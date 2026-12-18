#!/usr/bin/env python3
"""The pointer of a relay job (ruling R30; relay/DESIGN.md Sec. 3), made on the PC.

A relay is a braked job queued early under a list's key. When the key's inputs tree is deployed, checked and its dry run has passed,
the lead writes the key's pointer `late/<key>.ptr`; the relay reads it at start and runs the pointed tree's own helper (`--at-start`)
and job script. This tool makes the pointer's bytes and parses one:

  python slurm/relay_pointer.py make --key <key> --relay-job <relay id> --commit <40 hex> (--manifest <MANIFEST file> | --tree-sha256 <hex>)
         [--repo <git repo>] [--list-file <local copy of the list>] [--commit-file <the tree's COMMIT>] [--job-line "<T7 submit line>"]
         [--tree /projects/bjup/trap/repo_<c8>] [--out <file>]
  python slurm/relay_pointer.py void --key <key> --relay-job <relay id> --reason <text> [--out <file>]
  python slurm/relay_pointer.py --check <file>

Key: a fleet list's file stem (`t1spread_j1`: list runlists/t1spread_j1.tsv) or a run-list job `<list id>.<job>` (`dw_t7m14.m1`: list
runlists/dw_t7m14.jsonl, job m1). The list's bytes are read from git at --commit (`git show <commit>:runlists/<file>`) unless
--list-file is given. job_line is the words after "bash slurm/delta_submit.sh ":
  fleet key: the list's one `# job:` line, byte for byte;
  run-list key: the T7 generator's submit line (paper_icml/t7m14_2026-12-10/make_run_list.py, submit_lines()) for the job's
    time_limit in the list's header and the list's sha256, with `<tree sha256>` replaced by tree_sha256. A --job-line given (as the
    generator printed it, `submit:` and the `bash slurm/delta_submit.sh ` prefix allowed) must give the same words, or nothing is made.
Output: plain `key=value` lines, LF, in the order of FIELDS (VOID_FIELDS), nothing else; the same inputs give the same bytes but for
`written=`. --out writes a new file only (never over one); stdout otherwise. The pointer's sha256 goes to stderr.
--check prints `pointer ok kind=<full|void>` and the fields (exit 0), or `POINTER_FAULT <reason>` (exit 1).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FIELDS = ["relay_format", "key", "relay_job", "tree", "commit", "tree_sha256", "list", "list_sha256", "job_line", "written"]
VOID_FIELDS = ["relay_format", "key", "relay_job", "void"]
HELPER = "bash slurm/delta_submit.sh "
T7_GEN = "paper_icml/t7m14_2026-12-10/make_run_list.py"
TREE_ROOT = os.environ.get("RELAY_TREE_ROOT", "/projects/bjup/trap").rstrip("/") + "/repo_"   # the relay's own default (tests move it)
RE_KEY = re.compile(r"^([A-Za-z0-9_-]+)(?:\.([A-Za-z0-9_-]+))?$")
RE_HEX40 = re.compile(r"^[0-9a-f]{40}$")
RE_HEX64 = re.compile(r"^[0-9a-f]{64}$")
RE_JOBID = re.compile(r"^[1-9][0-9]*$")
RE_LIMIT = re.compile(r"^(?:[0-9]+-)?[0-9]{1,2}:[0-9]{2}:[0-9]{2}$")
RE_WORD = re.compile(r"^[A-Z][A-Z0-9_]*=[^\s]*$")
RE_PART = re.compile(r"^[A-Za-z0-9_-]+$")
RE_TEXT = re.compile(r"^[\x20-\x7e]+$")


class Fault(Exception):
    pass


def key_parts(key: str) -> Tuple[str, Optional[str], str]:
    """(list id, job or None, list path) of a key."""
    m = RE_KEY.match(key or "")
    if not m:
        raise Fault("key '%s' is neither a list stem nor <list id>.<job>" % key)
    lid, job = m.group(1), m.group(2)
    return lid, job, "runlists/%s.%s" % (lid, "jsonl" if job else "tsv")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def job_words(line: str) -> Tuple[str, str, Dict[str, str]]:
    w = line.split(" ")
    if len(w) < 3 or "" in w:
        raise Fault("job_line '%s' is not '<partition> <limit> VAR=value ...' with single blanks" % line)
    if not RE_PART.match(w[0]) or not RE_LIMIT.match(w[1]):
        raise Fault("job_line '%s': partition or limit malformed" % line)
    words: Dict[str, str] = {}
    for x in w[2:]:
        if not RE_WORD.match(x):
            raise Fault("job_line word '%s' is not VAR=value" % x)
        k, v = x.split("=", 1)
        if k in words:
            raise Fault("job_line names %s twice" % k)
        words[k] = v
    return w[0], w[1], words


def check_job_line(key: str, line: str, list_sha: Optional[str] = None, tree_sha: Optional[str] = None) -> None:
    _lid, job, lst = key_parts(key)
    _p, _l, words = job_words(line)
    if job is None:
        if words.get("MODE") != "fleet_calib" or words.get("FLEET_RUNS") != lst:
            raise Fault("key_mismatch: job_line of fleet key %s must say MODE=fleet_calib FLEET_RUNS=%s" % (key, lst))
    else:
        want = {"MODE": "runlist", "RUNLIST": lst, "RUNLIST_JOB": job}
        if list_sha:
            want["RUNLIST_SHA256"] = list_sha
        if tree_sha:
            want["TREE_SHA256"] = tree_sha
        for k, v in want.items():
            if words.get(k) != v:
                raise Fault("key_mismatch: job_line of key %s has %s=%s, not %s" % (key, k, words.get(k), v))


def fleet_job_line(data: bytes, lst: str) -> str:
    lines = [l for l in data.decode("utf-8").split("\n") if l.startswith("# job:")]
    if len(lines) != 1:
        raise Fault("%s holds %d '# job:' lines, not one" % (lst, len(lines)))
    l = lines[0]
    if "\r" in l or not l.startswith("# job: " + HELPER):
        raise Fault("%s: the '# job:' line does not begin '# job: %s' (or holds a CR)" % (lst, HELPER.strip()))
    return l[len("# job: " + HELPER):]


def t7_generator():
    spec = importlib.util.spec_from_file_location("relay_t7_make_run_list", str(REPO / T7_GEN))
    if spec is None or spec.loader is None:
        raise Fault("cannot load %s" % T7_GEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def runlist_job_line(data: bytes, lst: str, job: str, list_sha: str, tree_sha: str, given: Optional[str]) -> str:
    sys.path.insert(0, str(HERE / "delta"))
    import runlist as rl  # slurm/delta/runlist.py
    header, _runs, faults = rl.parse_list(data)
    if header is None or faults:
        raise Fault("%s does not parse: %s" % (lst, "; ".join(faults[:3])))
    jobs = header.get("jobs") or {}
    if job not in jobs:
        raise Fault("key_mismatch: %s has no job %s (jobs: %s)" % (lst, job, ", ".join(sorted(jobs))))
    limit = jobs[job]["time_limit"]
    built = None
    try:
        gen = t7_generator()
        built = gen.submit_lines(job, limit, list_sha, lst)[1]
    except Fault:
        raise
    except Exception as e:  # noqa: BLE001  (the generator cannot be loaded here: the given line alone, checked word by word)
        if given is None:
            raise Fault("the T7 generator cannot be loaded (%r): give --job-line as it printed it" % e)
    if built is not None:
        if not built.startswith(HELPER):
            raise Fault("the generator's submit line does not begin '%s'" % HELPER)
        built = built[len(HELPER):].replace("<tree sha256>", tree_sha)
    if given is not None:
        g = given.strip()
        g = g[len("submit:"):].strip() if g.startswith("submit:") else g
        g = g[len(HELPER):] if g.startswith(HELPER) else g
        g = g.replace("<tree sha256>", tree_sha)
        if "--dry-run" in g.split(" "):
            raise Fault("--job-line is the dry-run line, not the submit line")
        if built is not None and g != built:
            raise Fault("--job-line differs from the generator's submit line:\n  given: %s\n  built: %s" % (g, built))
        built = g
    _p, lim, _w = job_words(built)
    if lim != limit:
        raise Fault("job_line limit %s is not the list's time_limit %s for job %s" % (lim, limit, job))
    return built


def git_show(repo: Path, commit: str, path: str) -> bytes:
    r = subprocess.run(["git", "-C", str(repo), "show", "%s:%s" % (commit, path)], capture_output=True)
    if r.returncode != 0:
        raise Fault("git show %s:%s failed: %s" % (commit[:12], path, r.stderr.decode(errors="replace").strip()[:200]))
    return r.stdout


def resolve_commit(repo: Path, c: str) -> str:
    if RE_HEX40.match(c):
        return c
    r = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", c + "^{commit}"], capture_output=True, text=True)
    if r.returncode != 0 or not RE_HEX40.match(r.stdout.strip()):
        raise Fault("commit '%s' does not resolve to 40 hex in %s" % (c, repo))
    return r.stdout.strip()


def render(fields: Dict[str, str], order: List[str]) -> bytes:
    for k in order:
        v = fields[k]
        if "\n" in v or "\r" in v:
            raise Fault("field %s holds a line break" % k)
    return "".join("%s=%s\n" % (k, fields[k]) for k in order).encode("utf-8")


def make(a: argparse.Namespace) -> bytes:
    _lid, job, lst = key_parts(a.key)
    if not RE_JOBID.match(a.relay_job or ""):
        raise Fault("--relay-job '%s' is not a job id" % a.relay_job)
    repo = Path(a.repo) if a.repo else REPO
    commit = resolve_commit(repo, a.commit)
    c8 = commit[:8]
    if a.commit_file:
        first = Path(a.commit_file).read_bytes().decode("utf-8").replace("\r", "").split("\n")[0].split(" ")[0]
        if not re.match(r"^[0-9a-f]{8,40}$", first) or not commit.startswith(first):
            raise Fault("the COMMIT file names '%s', which is not a prefix of %s" % (first, commit))
    if (a.manifest is None) == (a.tree_sha256 is None):
        raise Fault("give exactly one of --manifest and --tree-sha256")
    tree_sha = sha(Path(a.manifest).read_bytes()) if a.manifest else a.tree_sha256
    if not RE_HEX64.match(tree_sha):
        raise Fault("tree sha256 '%s' is not 64 hex" % tree_sha)
    tree = a.tree or (TREE_ROOT + c8)
    if tree != TREE_ROOT + c8:
        raise Fault("tree %s is not %s%s (the folder of the commit)" % (tree, TREE_ROOT, c8))
    data = Path(a.list_file).read_bytes() if a.list_file else git_show(repo, commit, lst)
    if a.list_file and a.repo_check:
        if git_show(repo, commit, lst) != data:
            raise Fault("--list-file differs from %s at %s" % (lst, c8))
    list_sha = sha(data)
    if job is None:
        if a.job_line:
            raise Fault("--job-line is for a run-list key; a fleet key takes the list's '# job:' line")
        line = fleet_job_line(data, lst)
    else:
        line = runlist_job_line(data, lst, job, list_sha, tree_sha, a.job_line)
    check_job_line(a.key, line, list_sha if job else None, tree_sha if job else None)
    written = a.written or datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    f = dict(relay_format="1", key=a.key, relay_job=a.relay_job, tree=tree, commit=commit, tree_sha256=tree_sha, list=lst,
             list_sha256=list_sha, job_line=line, written=written)
    out = render(f, FIELDS)
    check_bytes(out)
    return out


def make_void(a: argparse.Namespace) -> bytes:
    key_parts(a.key)
    if not RE_JOBID.match(a.relay_job or ""):
        raise Fault("--relay-job '%s' is not a job id" % a.relay_job)
    if not RE_TEXT.match(a.reason or ""):
        raise Fault("--reason must be one line of printable ASCII")
    out = render(dict(relay_format="1", key=a.key, relay_job=a.relay_job, void=a.reason), VOID_FIELDS)
    check_bytes(out)
    return out


def check_bytes(b: bytes) -> Tuple[str, Dict[str, str]]:
    """('full' | 'void', fields) of a pointer's bytes; Fault otherwise."""
    if b"\r" in b:
        raise Fault("pointer_format: a CR byte")
    if not b.endswith(b"\n") or b"\n\n" in b or b.startswith(b"\n"):
        raise Fault("pointer_format: not LF-ended key=value lines (empty line or no final LF)")
    try:
        text = b.decode("utf-8")
    except UnicodeDecodeError:
        raise Fault("pointer_format: not UTF-8")
    names: List[str] = []
    f: Dict[str, str] = {}
    for l in text[:-1].split("\n"):
        if "=" not in l:
            raise Fault("pointer_format: line '%s' is not key=value" % l[:80])
        k, v = l.split("=", 1)
        if k in f:
            raise Fault("pointer_format: field %s twice" % k)
        f[k] = v
        names.append(k)
    if names == VOID_FIELDS:
        kind = "void"
    elif names == FIELDS:
        kind = "full"
    else:
        raise Fault("pointer_format: fields %s are neither %s nor %s" % (",".join(names), ",".join(FIELDS), ",".join(VOID_FIELDS)))
    if f["relay_format"] != "1":
        raise Fault("pointer_format: relay_format=%s, not 1" % f["relay_format"])
    _lid, job, lst = key_parts(f["key"])
    if not RE_JOBID.match(f["relay_job"]):
        raise Fault("pointer_format: relay_job '%s' is not a job id" % f["relay_job"])
    if kind == "void":
        if not RE_TEXT.match(f["void"]):
            raise Fault("pointer_format: void reason empty or not printable ASCII")
        return kind, f
    if not RE_HEX40.match(f["commit"]):
        raise Fault("pointer_format: commit is not 40 hex")
    if f["tree"] != TREE_ROOT + f["commit"][:8]:
        raise Fault("tree_path: tree %s is not %s%s" % (f["tree"], TREE_ROOT, f["commit"][:8]))
    for k in ("tree_sha256", "list_sha256"):
        if not RE_HEX64.match(f[k]):
            raise Fault("pointer_format: %s is not 64 hex" % k)
    if f["list"] != lst:
        raise Fault("key_mismatch: list %s is not the key's %s" % (f["list"], lst))
    check_job_line(f["key"], f["job_line"], f["list_sha256"] if job else None, f["tree_sha256"] if job else None)
    if not f["written"]:
        raise Fault("pointer_format: written is empty")
    return kind, f


def emit(b: bytes, out: Optional[str], key: str) -> None:
    if out:
        with open(out, "xb") as fh:
            fh.write(b)
    else:
        sys.stdout.buffer.write(b)
        sys.stdout.buffer.flush()
    print("pointer %s.ptr: %d bytes, sha256 %s%s" % (key, len(b), sha(b), (" -> " + out) if out else ""), file=sys.stderr)


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--check"]:
        if len(argv) != 2:
            print("usage: relay_pointer.py --check <file>", file=sys.stderr)
            return 2
        try:
            kind, f = check_bytes(Path(argv[1]).read_bytes())
        except (Fault, OSError) as e:
            print("POINTER_FAULT %s" % e)
            return 1
        print("pointer ok kind=%s" % kind)
        for k, v in f.items():
            print("%s=%s" % (k, v))
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make")
    m.add_argument("--key", required=True)
    m.add_argument("--relay-job", required=True)
    m.add_argument("--commit", required=True, help="the inputs commit (40 hex, or a name git resolves in --repo)")
    m.add_argument("--manifest", default=None, help="the tree's MANIFEST.sha256 (the one deploy_repo.sh uploaded)")
    m.add_argument("--tree-sha256", default=None, help="the sha256 of that manifest, as RECORD.md holds it")
    m.add_argument("--repo", default=None, help="the git repository holding --commit (default: the top of this tree)")
    m.add_argument("--list-file", default=None, help="a local copy of the list (default: git show <commit>:runlists/<file>)")
    m.add_argument("--repo-check", action="store_true", help="with --list-file: also compare it with git at --commit")
    m.add_argument("--commit-file", default=None, help="the deployed tree's COMMIT file: its first word must start --commit")
    m.add_argument("--job-line", default=None, help="run-list key: the generator's printed submit line (checked against a rebuild)")
    m.add_argument("--tree", default=None, help="default /projects/bjup/trap/repo_<c8>; any other value is refused")
    m.add_argument("--written", default=None, help=argparse.SUPPRESS)
    m.add_argument("--out", default=None)
    v = sp.add_parser("void")
    v.add_argument("--key", required=True)
    v.add_argument("--relay-job", required=True)
    v.add_argument("--reason", required=True)
    v.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    try:
        b = make(a) if a.cmd == "make" else make_void(a)
    except (Fault, OSError, json.JSONDecodeError) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2
    try:
        emit(b, a.out, a.key)
    except OSError as e:
        print("REFUSED: %s (nothing written)" % e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
