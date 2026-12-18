#!/usr/bin/env bash
# Write the tree manifest of a commit: the sha256 and the path of every file of its git archive, sorted by path in the C locale.
# Run on the PC (git is needed; the cluster has none):
#
#   bash slurm/delta/make_tree_manifest.sh <commit-ish> <out-file>
#
# The format is the one deploy_repo.sh writes (one line per file, "<64 hex digits><two blanks><path>"), made the same way: git archive
# of the same members, unpacked into a scratch folder, every regular file hashed. slurm/delta/verify_tree.py reads exactly this file.
# It lists neither COMMIT, MANIFEST.sha256 nor anything under logs/ (the archive has none of them). Prints one line,
#   manifest files=N sha256=<sha256 of the manifest file>        (that sha256 is the TREE_SHA256 a run-list job is given)
# Environment: TREE_REPO = the repository to read (default: the top of the repository this script is in).
# KEEP THE MEMBER LIST IN STEP WITH deploy_repo.sh: what is deployed is what is listed.
set -u
[ $# -eq 2 ] || { echo "usage: bash slurm/delta/make_tree_manifest.sh <commit-ish> <out-file>" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
repo="${TREE_REPO:-$(cd "$here/../.." && pwd)}"
full=$(git -C "$repo" rev-parse --verify "$1^{commit}") || { echo "make_tree_manifest: '$1' is not a commit of $repo" >&2; exit 1; }
out="$2"
members=""
for m in slurm src analysis calibration configs env scripts notes tests runlists prereg pytest.ini README.md .gitignore; do
  git -C "$repo" cat-file -e "$full:$m" 2>/dev/null && members="$members $m"
done
sha_of() { if command -v sha256sum >/dev/null 2>&1; then sha256sum < "$1" | cut -c1-64; else shasum -a 256 < "$1" | cut -c1-64; fi; }
tmp=$(mktemp -d) || exit 1
trap 'rm -rf "$tmp"' EXIT
# shellcheck disable=SC2086
git -C "$repo" archive --format=tar -o "$tmp/archive.tar" "$full" $members || { echo "make_tree_manifest: git archive failed" >&2; exit 1; }
mkdir "$tmp/x" && ( cd "$tmp/x" && tar -xf ../archive.tar ) || { echo "make_tree_manifest: cannot unpack the archive" >&2; exit 1; }
( cd "$tmp/x" && find . -type f | sed 's|^\./||' | LC_ALL=C sort | while IFS= read -r f; do printf '%s  %s\n' "$(sha_of "$f")" "$f"; done ) > "$tmp/manifest" || exit 1
[ -s "$tmp/manifest" ] || { echo "make_tree_manifest: the archive holds no file" >&2; exit 1; }
cp "$tmp/manifest" "$out" || exit 1
echo "manifest files=$(wc -l < "$out" | tr -d ' ') sha256=$(sha_of "$out")"
