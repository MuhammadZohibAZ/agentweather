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

case "${1:-}" in
  pull)
    mkdir -p "$STORE_DIR"
    if git fetch --depth=1 origin "$BRANCH" 2>/dev/null; then
      git archive "origin/$BRANCH" | tar -x -C "$STORE_DIR"
      echo "restored mirror from branch '$BRANCH': $(find "$STORE_DIR" -type f | wc -l) files"
    else
      echo "no '$BRANCH' branch yet (first run): starting with an empty mirror"
    fi
    ;;
  push)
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
