#!/usr/bin/env bash
# Keeps the free data mirror (data/store) in the repo's `store` branch.
#
#   scripts/store_branch.sh pull   # before a run: restore data/store from the branch
#   scripts/store_branch.sh push   # after a run : save data/store as a single fresh commit
#
# The branch always holds exactly ONE commit (force-pushed), so history never grows. Objects from
# the previous snapshot are fetched first, so git only uploads files that actually changed.
set -euo pipefail
STORE_DIR="data/store"
BRANCH="store"
MARKER="${RUNNER_TEMP:-/tmp}/store.restored"   # file count restored by pull; push checks it

case "${1:-}" in
  pull)
    mkdir -p "$STORE_DIR"
    # A failed download must never look like "first run": the push would then replace the whole
    # history with one hour of data (this happened on 2026-12-29). Ask GitHub whether the branch exists.
    for i in 1 2 3 4 5; do
      set +e; git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; rc=$?; set -e
      [ $rc -eq 0 ] || [ $rc -eq 2 ] && break
      echo "cannot reach GitHub (attempt $i)"; sleep $((i * 10))
    done
    if [ $rc -eq 2 ]; then
      echo "no '$BRANCH' branch yet (first run): starting with an empty mirror"
      echo 0 > "$MARKER"
    elif [ $rc -ne 0 ]; then
      echo "::error::cannot reach the '$BRANCH' branch; stopping so the saved data is not overwritten"; exit 1
    else
      for i in 1 2 3 4 5; do
        git fetch --depth=1 origin "$BRANCH" && break
        [ $i -eq 5 ] && { echo "::error::could not download the '$BRANCH' branch; stopping so the saved data is not overwritten"; exit 1; }
        echo "fetch failed, retry $i"; sleep $((i * 10))
      done
      git archive "origin/$BRANCH" | tar -x -C "$STORE_DIR"
      n=$(find "$STORE_DIR" -type f | wc -l | tr -d ' ')
      echo "$n" > "$MARKER"
      echo "restored mirror from branch '$BRANCH': $n files"
    fi
    ;;
  push)
    # Push only what was built on top of a complete download, and never a much smaller snapshot.
    [ -f "$MARKER" ] || { echo "::error::the mirror was not restored in this run; not pushing"; exit 1; }
    before=$(cat "$MARKER"); now_n=$(find "$STORE_DIR" -type f | wc -l | tr -d ' ')
    if [ "${ALLOW_STORE_SHRINK:-0}" != 1 ] && [ "$now_n" -lt $((before * 9 / 10)) ]; then
      echo "::error::snapshot has $now_n files but $before were restored; not pushing (set ALLOW_STORE_SHRINK=1 if intended)"; exit 1
    fi
    git config user.name  "agentweather-bot"
    git config user.email "agentweather-bot@users.noreply.github.com"
    export GIT_INDEX_FILE="${RUNNER_TEMP:-/tmp}/store.index"
    rm -f "$GIT_INDEX_FILE"
    git --work-tree="$STORE_DIR" add -A .
    TREE=$(git write-tree)
    COMMIT=$(echo "store snapshot $(date -u +%FT%TZ)" | git commit-tree "$TREE")
    for i in 1 2 3; do
      git push -f origin "$COMMIT:refs/heads/$BRANCH" && break
      echo "push failed, retry $i"; sleep $((i * 5))
    done
    unset GIT_INDEX_FILE
    echo "mirror saved to branch '$BRANCH'"
    ;;
  *) echo "usage: $0 pull|push"; exit 1 ;;
esac
