#!/usr/bin/env bash
# Download the pinned checkpoint and its drafter, and check every file against SHA256SUMS / DRAFT_SHA256SUMS.
#   ./fetch.sh            download what is missing of both (resumes partial files), then check both
#   ./fetch.sh check      only check (the drafter too when DRAFT_K is above 0)
#   RATE=8M ./fetch.sh    cap the download speed (curl --limit-rate), e.g. on Wi-Fi
# Public model: no Hugging Face token is needed or sent.
source "$(dirname "$0")/common.sh"
for tool in curl sha256sum; do command -v "$tool" >/dev/null || die "$tool is not installed"; done

# get URL DEST: one file, resumed if partly there.
get() {
  mkdir -p "$(dirname "$2")"
  # -q first: ignore ~/.curlrc, so only the options written here apply.
  curl -q -fL --proto '=https' --retry 5 --retry-delay 10 -C - ${RATE:+--limit-rate "$RATE"} -sS -o "$2" "$1" \
    || die "$2 did not download: run ./fetch.sh again to resume"
}

# download REPO REV DIR SUMS
download() {
  while read -r _ file; do
    say "$1: $file"
    get "https://huggingface.co/$1/resolve/$2/$file" "$3/$file"
  done < "$4"
}

# check DIR SUMS
check() {
  say "checking $1 against $2"
  (cd "$1" && sha256sum --quiet -c "$OLDPWD/$2") \
    || die "checksum mismatch: delete the file marked FAILED and run ./fetch.sh again"
  say "all $(( $(wc -l < "$2") )) files match"
}

case ${1:-} in
  '')
    download "$MODEL_REPO" "$MODEL_REV" "$MODEL_DIR" SHA256SUMS
    download "$DRAFT_REPO" "$DRAFT_REV" "$DRAFT_DIR" DRAFT_SHA256SUMS
    check "$MODEL_DIR" SHA256SUMS
    check "$DRAFT_DIR" DRAFT_SHA256SUMS ;;
  check)
    check "$MODEL_DIR" SHA256SUMS
    (( DRAFT_K == 0 )) || check "$DRAFT_DIR" DRAFT_SHA256SUMS ;;
  *) die "usage: ./fetch.sh [check]" ;;
esac
