#!/usr/bin/env bash
# Fetch the UNH capstone repo (rule-based detectors + 310 hand-labelled syllabi)
# at a pinned commit. The syllabi are real course documents with instructors'
# contact details, so they are downloaded for local evaluation and never
# redistributed from this repo (vendor/ is git-ignored).
set -euo pipefail
REPO=https://github.com/UNHM-TEAM-PROJECT/Spring2026-NEXUS.git
COMMIT=f7703319f2985498b8657c1b95bef04e5eae8125
DEST="$(dirname "$0")/../vendor/nexus"
if [ ! -d "$DEST/.git" ]; then git clone --quiet "$REPO" "$DEST"; fi
git -C "$DEST" checkout --quiet "$COMMIT"
echo "vendor/nexus @ $(git -C "$DEST" rev-parse --short HEAD)"
