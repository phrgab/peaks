#!/usr/bin/env bash
# Build the baseline of the results check in a new worktree: main with the open 0.6.1 PRs (#98-#108) merged,
# at the head commits the check used. Once those PRs are merged, main itself is the baseline.
#
# Usage, from a clone of phrgab/peaks with the PR branches fetched:
#     review/results-check-0.7/make_baseline.sh <new worktree dir> [<remote>, default origin]
set -euo pipefail
dir=$1
remote=${2:-origin}

git worktree add --detach "$dir" 8c1de87a7c6a45b05cc485dad15a37992d4f2192  # main
cd "$dir"
# PR heads, in PR order. #107 (fixes-batch) comes in with #108, which is built on it; its last commit
# (1eab02e, removing the unused peaks.core.process.angles) is in neither side of the check.
for head in \
    cd6e43b90a266633bc4e0580ae4f8e8f7ff1824b `# #98  fix-interpolator-edges` \
    3dba984e5e531d8b851398324ea7bba7bd7b51bc `# #99  fix-shirley-background` \
    682da7894efacbbe78f1dbcda21b88f0b396146d `# #100 fix-minor-issues` \
    07c32be09563252316f1ae164619e037df11eab9 `# #101 fix-plot-dcs-labels` \
    05d10939a36844beb8cf7d9bf940e21d2c547bd4 `# #102 degrid-improve` \
    29e136983f57bc9b85162c6bc5d980a6b7aafa31 `# #103 fix-ml` \
    8228940a38ae1d5b6a257a09b239438a25fa7c0a `# #104 sym-nfold-blend` \
    4a1249b3fa7e9ce86a5fd912e26bf3c423ed298e `# #105 bz-plots` \
    60badffc2844e7daa13d7cbf895a31cee621f497 `# #106 stack-projection` \
    aef2e11bee912becb923e01eb846b0b84c3dccbe `# #108 agents-md (with #107)`; do
    git cat-file -e "$head" 2>/dev/null || git fetch -q "$remote" "$head"
    if ! git merge -q --no-ff --no-edit "$head" >/dev/null 2>&1; then
        # CHANGELOG.md: keep the entries of both sides
        if git diff --name-only --diff-filter=U | grep -qx CHANGELOG.md; then
            git show :1:CHANGELOG.md > .cl.base
            git show :3:CHANGELOG.md > .cl.theirs
            git show :2:CHANGELOG.md > CHANGELOG.md
            git merge-file --union CHANGELOG.md .cl.base .cl.theirs
            rm .cl.base .cl.theirs
            git add CHANGELOG.md
        fi
        # AGENTS.md: #108 rewrites it; take its version
        if git diff --name-only --diff-filter=U | grep -qx AGENTS.md; then
            git checkout -q --theirs AGENTS.md && git add AGENTS.md
        fi
        # #104: the import lines of tools.py; keep the imports of both sides
        if git diff --name-only --diff-filter=U | grep -qx peaks/core/process/tools.py; then
            python3 - <<'PY'
import re
p = "peaks/core/process/tools.py"
s = open(p).read()
imports = """from numpy.fft import fft2, fftshift, ifft2, ifftshift
from scipy import ndimage
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.filters import apply_hysteresis_threshold
"""
s, n = re.subn(r"<<<<<<< .*?\n.*?>>>>>>> .*?\n", imports, s, flags=re.S)
assert n == 1 and "<<<<<<<" not in s, "unexpected conflict in tools.py"
open(p, "w").write(s)
PY
            git add peaks/core/process/tools.py
        fi
        if [ -n "$(git diff --name-only --diff-filter=U)" ]; then
            echo "Unexpected conflict merging $head:" >&2
            git diff --name-only --diff-filter=U >&2
            exit 1
        fi
        git commit -q --no-edit --no-verify
    fi
done
echo "Baseline built in $dir at $(git rev-parse --short HEAD)"
