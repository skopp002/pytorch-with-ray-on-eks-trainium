#!/usr/bin/env bash
# Register the notebook redaction filter (.gitattributes: *.ipynb filter=nbredact) in this clone's git config.
# Run once per clone, from anywhere in the repo. Your working copy keeps the real values; git stores redacted ones.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
top=$(git -C "$here" rev-parse --show-toplevel)
rel=${here#"$top"}; rel=${rel#/}
script="${rel:+$rel/}tools/redact_notebook.py"
git -C "$top" config filter.nbredact.clean "python3 $script"
git -C "$top" config filter.nbredact.required true      # a failing filter stops `git add` instead of storing secrets
git -C "$top" config filter.nbredact.smudge cat           # checkout/archive: stored notebooks are already redacted.
                                                          # A required filter needs both directions, or git archive fails.
echo "nbredact: git add now stores notebooks through $script"
# Re-stage notebooks already in the index so they go through the filter too.
git -C "$top" ls-files -z -- "${rel:+$rel/}*.ipynb" | xargs -0 -r git -C "$top" add --renormalize --

# Pre-commit check: no AWS account id in anything staged (tools/check_no_account_ids.py).
hook_cmd="python3 \"\$(git rev-parse --show-toplevel)/${rel:+$rel/}tools/check_no_account_ids.py\""
if hooks_path=$(git -C "$top" config --get core.hooksPath); then
    # A managed hooks directory (e.g. a company-wide one): don't replace it. Run the check from there, or by hand.
    echo "core.hooksPath is $hooks_path: not installing a pre-commit hook. Run before committing: $hook_cmd"
else
    hook="$(git -C "$top" rev-parse --git-path hooks)/pre-commit"
    if [ -e "$hook" ] && ! grep -q check_no_account_ids "$hook"; then
        printf '\n%s || exit 1\n' "$hook_cmd" >> "$hook"                     # keep the existing hook, add ours
    elif [ ! -e "$hook" ]; then
        printf '#!/bin/sh\n%s\n' "$hook_cmd" > "$hook"
    fi
    chmod +x "$hook"
    echo "pre-commit: $hook refuses commits that contain an AWS account id"
fi
