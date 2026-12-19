#!/usr/bin/env bash
# Build the engine image (IMAGE) from pinned inputs, each checked by hash before use: the base image by digest and
# layer list, and the PR's muse_glimmer.py by sha256.
#   ./build-image.sh      build (seconds once the base is here; the base is a ~10 GB pull the first time)
source "$(dirname "$0")/common.sh"
[[ $# -eq 0 ]] || die "usage: ./build-image.sh"
for tool in docker curl sha256sum; do command -v "$tool" >/dev/null || die "$tool is not installed"; done

layers_of() {
  docker image inspect --format '{{range .RootFS.Layers}}{{println .}}{{end}}' "$1" | grep .
}

# 1. The base, pulled by digest only, and proven by its layer list.
docker image inspect "$BASE_IMAGE" >/dev/null 2>&1 || docker pull "$BASE_IMAGE"
base_layers=$(layers_of "$BASE_IMAGE")
[[ $(sha256sum <<< "$base_layers" | cut -d' ' -f1) == "$BASE_LAYERS_SHA256" ]] \
  || die "$BASE_IMAGE is not the pinned build (its layer list does not hash to BASE_LAYERS_SHA256)"

# 2. Where the base's vLLM keeps the file the PR changes, asked of the base itself (no network, nothing kept).
target=$(docker run --rm --network none --entrypoint python3 "$BASE_IMAGE" -c \
  'import importlib.util as u; print(u.find_spec("vllm.model_executor.models.muse_glimmer").origin)' 2>/dev/null \
  | tail -n1)
[[ $target == /*/vllm/model_executor/models/muse_glimmer.py ]] || die "could not find muse_glimmer.py in the base"

# 3. The build context: a fresh folder, so nothing left from an earlier build gets in.
ctx=$(mktemp -d)
trap 'rm -rf "$ctx"' EXIT
url="https://raw.githubusercontent.com/$PR_REPO/$PR_COMMIT/vllm/model_executor/models/muse_glimmer.py"
curl -q -fL --proto '=https' --retry 5 --retry-delay 10 -sS -o "$ctx/muse_glimmer.py" "$url" \
  || die "muse_glimmer.py did not download"
[[ $(sha256sum "$ctx/muse_glimmer.py" | cut -d' ' -f1) == "$PR_FILE_SHA256" ]] \
  || die "muse_glimmer.py does not match PR_FILE_SHA256"
cp image/Dockerfile "$ctx/"

# 4. Build, stamped with the inputs' hash (start.sh checks it).
say "building $IMAGE: PR ${PR_COMMIT:0:8} on ${BASE_IMAGE##*@}"
docker build --pull=false -t "$IMAGE" --label "io.github.leo-dcfa.inputs=$INPUTS" \
  --build-arg BASE="$BASE_IMAGE" --build-arg TARGET="$target" "$ctx"

# 5. The result must start with the base's exact layers.
[[ $(layers_of "$IMAGE" | awk -v n="$(wc -l <<< "$base_layers")" 'NR <= n') == "$base_layers" ]] \
  || die "$IMAGE does not start with the base image's layers"
say "built $IMAGE (inputs ${INPUTS:0:12}). Next: ./start.sh"
