#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

git config core.hooksPath Test/dryruns/hooks
echo "Installed git hooks path: $(git config --get core.hooksPath)"
