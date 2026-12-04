#!/bin/bash
# Download the input data from Zenodo into bse/data/ (vertices.h5) and bubble/data/ (realbubble_*.h5) and check their
# SHA-256 sums. Files that are already present and correct are not downloaded again.
#   ./fetch_data.sh
set -e
cd "$(dirname "$0")"
RECORD=24831862
URL=https://zenodo.org/records/$RECORD/files
mkdir -p bse/data bubble/data
sums=$(curl -fsSL --retry 3 "$URL/SHA256SUMS?download=1")
while read -r sum name; do
  case $name in vertices.h5) dir=bse/data ;; *) dir=bubble/data ;; esac
  if ! { [ -f "$dir/$name" ] && echo "$sum  $dir/$name" | sha256sum -c --status; }; then
    curl -fL --retry 3 -o "$dir/$name" "$URL/$name?download=1"
    echo "$sum  $dir/$name" | sha256sum -c
  fi
done <<< "$sums"
echo "all input files present and verified"
