#!/bin/bash
# Fetch tensor4all-rs at the commit used for the paper and apply the three changes the BSE driver was run with
# (tensor4all-rs.patch): a bond cap and SVD policy for the zip-up start of the variational fit, an O(χ³) instead
# of O(χ⁴) loop for the norm of a tensor train, and one retry of a failed SVD on the rescaled matrix.
#   ./setup.sh            -> tensor4all-rs/ next to this script, then: cargo build --release
set -e
cd "$(dirname "$0")"
REV=dcc91f58d0029467e97eeae8254bf57533566693
if [ ! -d tensor4all-rs ]; then
  git clone --quiet https://github.com/tensor4all/tensor4all-rs.git tensor4all-rs
fi
cd tensor4all-rs
git checkout --quiet "$REV"
git apply --check ../tensor4all-rs.patch && git apply ../tensor4all-rs.patch
echo "tensor4all-rs at $(git rev-parse --short HEAD) with tensor4all-rs.patch applied"
