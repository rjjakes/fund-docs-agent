#!/bin/bash
# Downloads the Artemis PDFs listed in documents.txt into data/pdfs/.
# It stops if a file is not the one the project's results were built from.
#
# Usage, from any folder: ./download_pdfs.sh [document list] [folder]
# Each line of the document list is a file's SHA-256 hash and its URL, separated by two spaces.
set -euo pipefail

root="$(cd "$(dirname "$0")" && pwd)"
document_list="${1:-$root/documents.txt}"
folder="${2:-$root/data/pdfs}"
mkdir -p "$folder"

while read -r hash url; do
    file="$folder/$(basename "$url")"
    # A file that is already here is not downloaded again, but it is still checked.
    if [ ! -s "$file" ]; then
        curl --fail --silent --show-error --location --max-time 90 --output "$file" "$url"
    fi
    # Artemis replaces a document when it updates it, and a different document would give different results.
    if ! echo "$hash  $file" | shasum -a 256 --check --status; then
        echo "$file is not the file the results were built from: its SHA-256 hash differs. Delete it to download it again." >&2
        exit 1
    fi
done < "$document_list"

echo "$(wc -l < "$document_list" | tr -d ' ') PDFs in $folder, each matching its hash."
