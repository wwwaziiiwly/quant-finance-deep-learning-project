#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
destination="${1:-$script_dir/market_repo_latest_data}"
snapshot="$script_dir/data_snapshot.json"
revision="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["revision"])' "$snapshot")"
repo="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["github_repository"])' "$snapshot")"

if [[ -e "$destination" ]]; then
  if [[ -d "$destination/.git" && -d "$destination/data" ]] &&
     [[ "$(git -C "$destination" rev-parse HEAD)" == "$revision" ]]; then
    printf '%s\n' "$destination/data"
    exit 0
  fi
  printf 'Choose a fresh checkout directory. Existing path: %s\n' "$destination" >&2
  exit 2
fi

export GIT_LFS_SKIP_SMUDGE=1
mkdir -p -- "$(dirname -- "$destination")"
staging="$(mktemp -d "$(dirname -- "$destination")/.chronos-data.XXXXXXXX")"
trap 'rm -rf -- "$staging"' EXIT
git clone --filter=blob:none --no-checkout --single-branch --branch main \
  "https://github.com/$repo.git" "$staging"
git -C "$staging" sparse-checkout set --cone data
git -C "$staging" checkout --detach "$revision"
mv -T -- "$staging" "$destination"
printf '%s\n' "$destination/data"
