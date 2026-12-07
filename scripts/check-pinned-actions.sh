#!/usr/bin/env bash
# Fails if any `uses:` in .github/workflows is not pinned to a full 40-character
# commit SHA. Local actions (`uses: ./path`) have no SHA and are allowed.
set -euo pipefail

cd "$(dirname "$0")/.."
dir=".github/workflows"

if [ ! -d "$dir" ]; then
  echo "no $dir directory; nothing to check"
  exit 0
fi

bad=0
checked=0
while IFS= read -r match; do
  file=${match%%:*}
  rest=${match#*:}
  line=${rest%%:*}
  text=${rest#*:}
  # Extract the value after `uses:`, dropping quotes and any trailing comment.
  ref=$(printf '%s\n' "$text" | sed -E 's/^[[:space:]]*-?[[:space:]]*uses:[[:space:]]*//; s/[[:space:]]+#.*$//; s/["'\'']//g; s/[[:space:]]+$//')
  case "$ref" in
    ./*) continue ;;
  esac
  checked=$((checked + 1))
  if ! printf '%s\n' "$ref" | grep -Eq '^[^@[:space:]]+@[0-9a-f]{40}$'; then
    echo "NOT PINNED: $file:$line: $ref"
    bad=$((bad + 1))
  fi
done < <(grep -nE '^[[:space:]]*-?[[:space:]]*uses:' "$dir"/*.yml "$dir"/*.yaml 2>/dev/null || true)

if [ "$bad" -ne 0 ]; then
  echo "$bad action reference(s) not pinned to a full commit SHA"
  exit 1
fi
echo "all $checked action reference(s) pinned to full commit SHAs"
