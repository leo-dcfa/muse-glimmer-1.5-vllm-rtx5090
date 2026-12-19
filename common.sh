# shellcheck shell=bash disable=SC2034  # sourced: URL, LABEL and INPUTS are used by the scripts that source it
# Shared by start.sh, stop.sh, fetch.sh, build-image.sh and check.sh: loads the settings.
# Not meant to be run on its own.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

die() { echo "error: $*" >&2; exit 1; }
say() { echo "[$(basename "$0")] $*"; }

KEYS=(BASE_IMAGE BASE_LAYERS_SHA256 PR_REPO PR_COMMIT PR_FILE_SHA256 IMAGE
      MODEL_REPO MODEL_REV MODEL_DIR DRAFT_REPO DRAFT_REV DRAFT_DIR
      BIND PORT SERVED_NAME API_KEY_FILE NAME GPU RESTART
      EGRESS NET_NAME NET_SUBNET NET_IP
      SHM_SIZE CACHE_DIR CONTEXT MAX_SEQS GPU_UTIL KV_DTYPE DRAFT_K VISION VIDEO)

# Say which settings your shell overrides, so an exported PORT or NAME from elsewhere can't change the recipe unseen.
from_env=()
for key in "${KEYS[@]}"; do
  if [[ -n ${!key+set} ]]; then from_env+=("$key=${!key}"); fi
done
if (( ${#from_env[@]} )); then say "from your environment: ${from_env[*]}" >&2; fi

# Read KEY=value lines without running them. Environment wins over .env, .env over recipe.env.
# $HOME is the only expansion done, so .env can say MODEL_DIR=$HOME/models/... like recipe.env.
load() {
  local file=$1 line key value seen=" "
  while IFS= read -r line || [[ -n $line ]]; do
    [[ $line =~ ^[[:space:]]*(#|$) ]] && continue
    [[ $line =~ ^([A-Z_][A-Z0-9_]*)=(.*)$ ]] || die "$file: not a KEY=value line: $line"
    key=${BASH_REMATCH[1]} value=${BASH_REMATCH[2]}
    [[ " ${KEYS[*]} " == *" $key "* ]] || die "$file: unknown setting $key"
    [[ $seen != *" $key "* ]] || die "$file: $key is set twice"
    seen+="$key "
    [[ -n ${!key+set} ]] && continue
    value=${value//\$HOME/$HOME}
    printf -v "$key" '%s' "$value"
  done < "$file"
}
[[ -f .env ]] && load .env
load recipe.env

# Refuse values that would end up somewhere unexpected on the docker command line.
[[ $PORT =~ ^[0-9]+$ && $GPU =~ ^[0-9]+$ && $CONTEXT =~ ^[0-9]+$ && $MAX_SEQS =~ ^[0-9]+$ && $DRAFT_K =~ ^[0-9]+$ ]] \
  || die "PORT, GPU, CONTEXT, MAX_SEQS and DRAFT_K must be whole numbers"
[[ $BIND =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] \
  || die "BIND must be an IPv4 address like 127.0.0.1 (docker takes no names)"
[[ $EGRESS =~ ^(on|off)$ ]] || die "EGRESS is on or off"
[[ $NET_NAME =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || die "NET_NAME is not a valid docker network name"
[[ $NET_SUBNET =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}/[0-9]{1,2}$ && $NET_IP =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] \
  || die "NET_SUBNET must look like 172.31.90.0/24 and NET_IP like 172.31.90.2"
[[ $GPU_UTIL =~ ^0\.[0-9]+$ ]] || die "GPU_UTIL must be a fraction like 0.60"
[[ $KV_DTYPE =~ ^(fp8|auto)$ ]] || die "KV_DTYPE is fp8 or auto"
[[ $VISION =~ ^(on|off)$ ]] || die "VISION is on or off"
[[ $VIDEO =~ ^(on|off)$ ]] || die "VIDEO is on or off"
[[ $NAME =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || die "NAME is not a valid container name"
[[ $SERVED_NAME =~ ^[a-zA-Z0-9][a-zA-Z0-9_.:-]*$ ]] || die "SERVED_NAME has characters a model id should not have"
[[ $MODEL_REV =~ ^[0-9a-f]{40}$ && $DRAFT_REV =~ ^[0-9a-f]{40}$ && $PR_COMMIT =~ ^[0-9a-f]{40}$ ]] \
  || die "MODEL_REV, DRAFT_REV and PR_COMMIT must be full 40-character commits"
[[ $MODEL_REPO =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ && $DRAFT_REPO =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ \
   && $PR_REPO =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || die "MODEL_REPO, DRAFT_REPO and PR_REPO must be owner/name"
[[ $MODEL_DIR != *:* && $DRAFT_DIR != *:* && $CACHE_DIR != *:* ]] \
  || die "MODEL_DIR, DRAFT_DIR and CACHE_DIR must not contain ':' (docker -v splits on it)"
[[ $BASE_IMAGE =~ ^[a-z0-9./_-]+@sha256:[0-9a-f]{64}$ ]] \
  || die "BASE_IMAGE must be pinned by digest (name@sha256:...)"
[[ $BASE_LAYERS_SHA256 =~ ^[0-9a-f]{64}$ && $PR_FILE_SHA256 =~ ^[0-9a-f]{64}$ ]] \
  || die "BASE_LAYERS_SHA256 and PR_FILE_SHA256 must be sha256 hex"
[[ $IMAGE =~ ^[a-z0-9][a-z0-9._/-]*:[A-Za-z0-9._-]+$ ]] || die "IMAGE must be a local name:tag"

# Where this machine reaches the server. With EGRESS=off it is the container's own address on NET_NAME, port 8000.
URL="http://127.0.0.1:$PORT"
[[ $BIND == 127.0.0.1 || $BIND == 0.0.0.0 ]] || URL="http://$BIND:$PORT"
[[ $EGRESS == on ]] || URL="http://$NET_IP:8000"
api_key() { [[ -z $API_KEY_FILE ]] || head -n1 "$API_KEY_FILE"; }
# The label start.sh puts on its container, and the only containers stop.sh will touch.
LABEL=io.github.leo-dcfa.recipe=muse-glimmer-1.5-vllm-rtx5090
# What the image is built from. build-image.sh stamps it on the image, start.sh refuses an image with another stamp.
INPUTS=$( { printf '%s\n' "$BASE_IMAGE" "$BASE_LAYERS_SHA256" "$PR_REPO" "$PR_COMMIT" "$PR_FILE_SHA256"
            cat image/Dockerfile; } | sha256sum | cut -d' ' -f1)
