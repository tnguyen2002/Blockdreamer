"""Keep the textcraft/ folder of the Halo Competition repo in step with this repo's main branch.

The competition entry (YashSax/halo-private, branch work) holds a copy of this repo in blockdreamer/. This copies
every file of origin/main there, except *.log files and files over 10 MB (the competition takes no file over
10 MB), commits it in a local clone of halo-private with a Synced-From trailer, and with --push pushes it.

It refuses to run when blockdreamer/ in halo-private was changed since the last sync, so an edit made there is
never overwritten: bring that edit into this repo first, or pass --force to drop it.

    python scripts/halo_sync.py [--push] [--force] [--halo <clone>]    (default clone: ../halo-private)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

MAX_BYTES = 10_000_000
FOLDER = "blockdreamer"  # the folder in halo-private (named textcraft/ until Dec 13)
BRANCH = "work"


def git(repo: Path, *args: str, binary: bool = False):
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if out.returncode:
        raise subprocess.CalledProcessError(out.returncode, f"git -C {repo} {' '.join(args)}",
                                            stderr=out.stderr.decode().strip())
    return out.stdout if binary else out.stdout.decode()


def tree(repo: Path, rev: str, prefix: str = "", limit: bool = False) -> dict[str, tuple[str, str]]:
    """path -> (mode, blob id) of every file under prefix at rev; with limit, the files the copy takes."""
    files = {}
    raw = git(repo, "ls-tree", "-r", "-l", "-z", rev, *([prefix] if prefix else []))
    for entry in filter(None, raw.split("\0")):
        meta, path = entry.split("\t", 1)
        mode, kind, blob, size = meta.split()
        if kind != "blob":
            continue
        if limit and (path.endswith(".log") or mode == "120000" or int(size) > MAX_BYTES):
            continue
        files[path[len(prefix):]] = (mode, blob)
    return files


def last_synced(tc: Path, halo: Path, copy: dict[str, tuple[str, str]]) -> str | None:
    """The textcraft commit halo-private's copy was made from: its Synced-From trailer, else the newest main
    commit whose files match the copy exactly (syncs made by hand carry no trailer)."""
    trailers = git(halo, "log", "--format=%(trailers:key=Synced-From,valueonly)", f"origin/{BRANCH}", "--", FOLDER)
    synced = next((line.strip() for line in trailers.splitlines() if line.strip()), None)
    if synced:
        return synced
    for rev in git(tc, "rev-list", "--first-parent", "-200", "origin/main").split():
        if tree(tc, rev, limit=True) == copy:
            return rev
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--halo", type=Path, help="local clone of halo-private (default: halo-private next to textcraft)")
    ap.add_argument("--push", action="store_true", help=f"push the {BRANCH} branch to halo-private after committing")
    ap.add_argument("--force", action="store_true", help="overwrite changes made to textcraft/ in halo-private")
    args = ap.parse_args()

    tc = Path(git(Path(__file__).resolve().parent, "rev-parse", "--path-format=absolute", "--git-common-dir").strip()).parent
    halo = (args.halo or tc.parent / "halo-private").resolve()
    if not (halo / ".git").exists():
        sys.exit(f"no clone of halo-private at {halo}: git clone -b {BRANCH} "
                 f"https://github.com/YashSax/halo-private.git {halo}")

    git(tc, "fetch", "-q", "origin", "main")
    git(halo, "fetch", "-q", "origin", BRANCH)
    if git(halo, "rev-parse", "--abbrev-ref", "HEAD").strip() != BRANCH:
        sys.exit(f"{halo} is not on the {BRANCH} branch")
    if git(halo, "status", "--porcelain"):
        sys.exit(f"{halo} has uncommitted changes: commit or discard them first")
    try:
        git(halo, "merge", "-q", "--ff-only", f"origin/{BRANCH}")
    except subprocess.CalledProcessError:
        sys.exit(f"{halo}: local {BRANCH} and origin/{BRANCH} have diverged; reconcile them first")

    src = git(tc, "rev-parse", "origin/main").strip()
    want = tree(tc, src, limit=True)
    have = tree(halo, "HEAD", f"{FOLDER}/")
    if want == have:
        print(f"already in step: {FOLDER}/ matches textcraft {src[:7]}")
        return

    base = last_synced(tc, halo, have)
    if not base and not args.force:
        sys.exit(f"{FOLDER}/ in halo-private matches no recent textcraft commit, so edits made there can't be told "
                 "apart from textcraft's own. Check them, then rerun with --force to overwrite them.")
    expected = tree(tc, base, limit=True) if base else have
    if expected != have and not args.force:
        changed = sorted(p for p in set(have) | set(expected) if have.get(p) != expected.get(p))
        sys.exit(f"{FOLDER}/ in halo-private was changed since it was synced from textcraft {base[:7]}:\n  "
                 + "\n  ".join(changed) + "\nBring those edits into textcraft first, or rerun with --force to "
                 "overwrite them.")

    for path in sorted(set(have) - set(want)):
        git(halo, "rm", "-q", f"{FOLDER}/{path}")
    for path, (mode, blob) in want.items():
        if have.get(path) == (mode, blob):
            continue
        dest = halo / FOLDER / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(git(tc, "cat-file", "blob", blob, binary=True))
        dest.chmod(0o755 if mode == "100755" else 0o644)
    git(halo, "add", "-A", FOLDER)
    # a file textcraft tracks despite its .gitignore (one added with git add -f) is ignored here too: add it anyway
    written = [f"{FOLDER}/{p}" for p, mb in want.items() if have.get(p) != mb]
    for i in range(0, len(written), 200):
        git(halo, "add", "-f", "--", *written[i:i + 200])

    subjects = git(tc, "log", "--first-parent", "--format=- %s", f"{base}..{src}").strip() if base else ""
    message = (f"textcraft: sync to tnguyen2002/textcraft@{src[:7]}\n\n"
               + (f"{subjects}\n\n" if subjects else "") + f"Synced-From: {src}\n")
    subprocess.run(["git", "-C", str(halo), "commit", "-q", "-F", "-"], input=message.encode(), check=True)
    print(git(halo, "log", "-1", "--stat", "--format=%h %s").rstrip())
    if args.push:
        git(halo, "push", "-q", "origin", BRANCH)
        print(f"pushed to halo-private {BRANCH}")
    else:
        print(f"committed in {halo}; push with: git -C {halo} push origin {BRANCH}  (or rerun with --push)")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(f"{e.cmd} failed: {e.stderr}")
