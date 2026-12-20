# Muse Glimmer 1.5 on one RTX 5090, with upstream vLLM

A recipe: it serves [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) on a single
32 GB RTX 5090 from Meta's own NVFP4 checkpoint and its DFlash2 drafter, on vLLM's nightly image plus the one file
Meta's vLLM pull request changes. The base image, that file and all 24 checkpoint files are pinned by hash and checked
before use. The server runs as your user in a container with no capabilities, a read-only image and no route out to
any network, and has a smoke test that fails when something is wrong.

Measured on the 5090: 204 tok/s for one request, 476 tok/s across four, ~9,000 tok/s prefill, and room for about
686,000 tokens of KV cache: one request may use 524,288.

## What it runs

| | |
|---|---|
| Model | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` at commit `10be8b0a` (Apache-2.0, plus Meta's Muse Glimmer 1.5 Usage Policy): a 29.6B dense transformer with a vision encoder, 52 layers, 1,048,576-token context |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` at commit `29586efd`: Meta's DFlash2 drafter for that checkpoint (~2.8B, 5 layers, NVFP4) |
| Engine | vLLM's nightly image for main at `bbeefbde` (2026-12-18), pinned by index digest `sha256:2abda28d…`, plus `muse_glimmer.py` from [vllm#75696](https://github.com/vllm-project/vllm/pull/75696) at `9a768a06`. It reports vLLM `0.36.0rc1.dev355+gbbeefbde4`, torch 2.14.0+cu132 |
| GPU | one RTX 5090 (32 GB, SM120): 18.2 GiB of weights with the drafter, 10.1 GiB of KV cache, 29.9 GB in use |
| Host | ~5 GiB of RAM for the container, 19.3 GB of disk for the weights, 35.6 GB for the image |
| API | OpenAI-compatible, `http://172.31.92.2:8000/v1` (the container's own address, reachable from this machine only), model id `muse-glimmer-1.5` |

vLLM already serves the Glimmer architecture, but not what 1.5 adds: vision and video, and the NVFP4 checkpoint's
quantized vision encoder. Meta's changes for that are [vllm#75696](https://github.com/vllm-project/vllm/pull/75696),
a draft pull request that changes one file, `vllm/model_executor/models/muse_glimmer.py`. `build-image.sh` puts the
PR's copy of that file on vLLM's own nightly image and nothing else (see [`image/Dockerfile`](image/Dockerfile)).

The PR branched from main at `0baddc70`, and main's `muse_glimmer.py` is byte-identical at `0baddc70` and at the
nightly's `bbeefbde` (git blob `41725b2f` at both). So the image is exactly the PR applied to that nightly. The file
was read before it was pinned: it is model code (layers, weight loading, the vision and video input path) and does no
network, file or process work of its own.

## Quick start

```bash
git clone https://github.com/leo-dcfa/muse-glimmer-1.5-vllm-rtx5090 && cd muse-glimmer-1.5-vllm-rtx5090
./fetch.sh          # 17.4 GB model + 1.9 GB drafter into ~/models, then checks every file
./build-image.sh    # pulls the base by digest, checks it and the PR's file, builds the image in seconds
./start.sh          # checks image and weights, starts, waits until it answers
./check.sh          # 10 checks (11 with a key); exit 1 if any fails
./stop.sh           # stops and removes the container, freeing the GPU
```

Needs Docker with the NVIDIA container toolkit, `curl`, `sha256sum` and `python3`. A start takes ~75 seconds once
its kernels are cached; the first takes longer while it compiles them. To change a setting, put `KEY=value` in a
`.env` file next to `start.sh`, or set it for one run: `CONTEXT=131072 ./start.sh`.

## Fitting 32 GB

Nothing is re-quantized: the checkpoint is Meta's own quantization-aware-trained NVFP4 release, 17.4 GB as shipped.
Every language-model weight is NVFP4. The feed-forward layers also compute in NVFP4, which vLLM runs on FlashInfer's
CUTLASS FP4 kernels. Attention and the output layer compute in BF16 from NVFP4 weights, as the model card specifies,
which vLLM runs on its Marlin kernels. The log's line "Your GPU does not have native support for FP4 computation" is
about those Marlin layers only.

What decides the context is the vision encoder. With video on, vLLM reserves room in its memory profile for one whole
video (76,800 encoder tokens). That left 2.7 GiB of KV cache, and one 262,144-token request needs 3.8 GiB, so the
server refused to start. `VIDEO=off` (the default) passes `--limit-mm-per-prompt '{"video":0}'`: images still work,
the profile shrinks, and the KV cache grows to 10.1 GiB.

The KV cache is cheap for a 30B model: only 13 of the 52 layers keep the whole context (2 KV heads of 128), and the
other 39 keep the last 2,048 tokens. A token of context costs ~13 KB at bf16.

## Settings

Every setting is in [`recipe.env`](recipe.env) with what it does. The ones you are most likely to change:

| Setting | Default | |
|---|---|---|
| `CONTEXT` | `524288` | longest prompt + reply of one request. The model's own limit is 1,048,576; 1M does not fit on 32 GB |
| `MAX_SEQS` | `4` | requests decoded at once; they share the KV cache's ~686K tokens |
| `KV_DTYPE` | `auto` | bf16. `fp8` halves the cache. Meta trained the 13 full-context layers' cache in NVFP4; that is not tried here |
| `DRAFT_K` | `15` | tokens the DFlash2 drafter proposes a step, as Meta's guide uses; `0` turns drafting off |
| `VISION` | `on` | `off` serves text only and does not load the vision tower |
| `VIDEO` | `off` | see "Fitting 32 GB" |
| `EGRESS` | `off` | `off`: a Docker network with no route out, the server at `NET_IP:8000`. `on`: Docker's default bridge and a port published on `BIND:PORT` |
| `NET_NAME`, `NET_SUBNET`, `NET_IP` | `muse-glimmer-net`, `172.31.92.0/24`, `172.31.92.2` | the network `start.sh` makes for `EGRESS=off`, and the server's address in it |
| `BIND`, `API_KEY_FILE` | `127.0.0.1`, none | used with `EGRESS=on`; any other address needs a key file |

### The server flags, one by one

| Flag | Why |
|---|---|
| no `--trust-remote-code` | not needed: vLLM has the architecture and the checkpoint ships no Python |
| `--generation-config auto` | a request that sends no sampling settings gets the checkpoint's own: temperature 1.0, top_p 0.95, top_k 64 |
| `--max-model-len`, `--max-num-seqs`, `--gpu-memory-utilization` | `CONTEXT`, `MAX_SEQS`, `GPU_UTIL` |
| `--kv-cache-dtype auto` | `KV_DTYPE` |
| `--enable-prefix-caching` | a prompt that starts like an earlier one reuses its cache |
| `--reasoning-parser muse_glimmer` | moves the reasoning out of the answer into the `reasoning` field |
| `--enable-auto-tool-choice --tool-call-parser muse_glimmer` | tool calls come back as `tool_calls`, not text |
| `--speculative-config {"method":"dflash","model":"/draft","num_speculative_tokens":15}` | Meta's drafter proposes up to 15 tokens and the model checks them in one pass, keeping only its own output. About 3.2 tokens were produced a step in the benchmark |
| `--limit-mm-per-prompt '{"video":0}'` | only with `VIDEO=off` |
| `--language-model-only` | only with `VISION=off` |

### Reasoning effort

Send `reasoning_effort` in the request: `low`, `medium`, `high` or `xhigh` (the default). The chat template turns
them into a reasoning strength of 8, 32, 256 or 512, and raises on any other word, so `none` gets HTTP 400: this model
has no thinking-off. `check.sh` asks at all four levels (every one answered right, with reasoning in its own field)
and checks that `none` is refused.

## What makes it safe

Each line names the code that does it. A setting is called a setting.

- **The image is built from pinned inputs.** `build-image.sh` pulls the base only by digest and compares the sha256
  of its layer list with `BASE_LAYERS_SHA256`; it downloads the PR's file over HTTPS at one commit and compares its
  sha256 with `PR_FILE_SHA256`; it builds in an empty folder and checks the result starts with the base's exact
  layers. The base's hashes were read from Docker Hub's own manifest and config and matched against the pulled image.
- **The image that starts is that build.** The build is labelled with a hash of all its inputs (the pins and
  `image/Dockerfile`); `start.sh` recomputes it and refuses an image whose label differs, or whose layers do not
  start with the base's.
- **The weights are the pinned ones.** `fetch.sh` downloads over HTTPS only from one commit and runs `sha256sum -c`
  over all 17 model files and 7 drafter files. `start.sh` repeats the check whenever a file's path, size, inode,
  modify time or change time differs from the last verified start.
- **Nothing outside vLLM loads.** The Dockerfile sets `VLLM_PLUGINS=""`, and no `--trust-remote-code`.
- **The server is not root and cannot become it.** `--user` is your uid, `--cap-drop ALL`, `no-new-privileges`
  (`docker inspect` on the running container: `user=1000:1000 capdrop=[ALL] secopt=[no-new-privileges]`,
  not privileged).
- **It does not share the host's memory segments.** A private 8 GiB `/dev/shm`, not `--ipc=host`.
- **It can write to one folder.** The image is read-only (`--read-only`) and so are the weights and the drafter; the
  only writable mount is the kernel cache under `CACHE_DIR`, one folder per image. `/tmp` is a 2 GiB memory disk that
  is gone when the container stops. `--pids-limit 4096` caps how many processes it can start.
- **It has no route out, and nothing off the machine can reach it.** With `EGRESS=off` (the default) the container
  sits on a Docker network made with `--internal`: no gateway, no published port. This machine reaches the server at
  `http://NET_IP:8000`. One thing stays open: the container can reach services this machine listens on at **every**
  address (for example an SSH server on `0.0.0.0`), through the network's own gateway address. Closing that takes a
  host firewall rule, which needs root and is not part of this recipe.
- **Sharing it needs a key.** `EGRESS=on` publishes the port on `BIND=127.0.0.1`. Another address makes `start.sh`
  refuse unless `API_KEY_FILE` names a file of mode 600 or 400 with a key of 16+ characters. This code is the same as
  in the recipe this one was adapted from, where it was tested; it was not re-tested here.
- **It is told not to phone out.** `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `VLLM_NO_USAGE_STATS`, `DO_NOT_TRACK`.
  These are settings the software honours; the wall is the network above. With `EGRESS=on` they are all there is.
- **The settings are data.** `common.sh` reads `.env` and `recipe.env` as text and never runs them, refuses unknown
  or repeated keys, prints every value taken from your environment, and checks the shape of each value that reaches
  the docker command.
- **`stop.sh` and a restart touch only this recipe's container**, found by its label.

What it does not do: review the nightly image's code beyond the one file it adds.

## Performance

RTX 5090, the defaults above, measured 2026-12-19 with `reasoning_effort: low`, temperature 0.7, a fixed panel of six
prompts, token counts from the server's usage stats.

| | |
|---|---|
| One request, decode | 204 tok/s (median of 6; 155–350) |
| Four requests at once | 476 tok/s in total (median of 8 rounds of 4 streams; 113–301 a stream) |
| Prefill | 9,360 tok/s at 2.9K tokens, 8,220 tok/s at 21.7K (second run, kernels compiled) |
| Time to first token, short prompt | 42 ms |
| Tokens a DFlash2 step | 3.2 (2.2 drafted tokens accepted on average, plus the model's own) |
| KV cache | 685,516 tokens at `CONTEXT=524288` (635,978 at 262,144, the first measurement) |
| Start | ~76 s with kernels cached |
| GPU memory in use | 29.9 of 32 GB |

The one-request figure is not from the first run after a start: the smoke test had run before it. Speed varies a lot
by prompt (155–350 tok/s) because the drafter's hit rate does. For scale on the same card, a 35B mixture-of-experts
model with 3B active parameters (Qwen4-35B-A3B, MXFP4 experts, MTP drafting) measured 262 tok/s for one request and
17,900 tok/s prefill in the same benchmark; Glimmer computes all 29.6B parameters for every token.

## Limits

- No video. Turning it on needs a shorter context: about 175,000 tokens fit with `VIDEO=on` (set `CONTEXT=172032`).
- The KV cache holds ~686K tokens in all. One request may use 524,288; a second that long does not fit beside it, and
  vLLM then pauses one and recomputes it later. Long prompts are slow to read: a 333,482-token prompt took 110 s to
  answer and a 489,545-token one 217 s (2026-12-21, one fact hidden at 37% of each; both answers right).
- The engine is a nightly plus a draft pull request. Move the pin to a vLLM release when one includes the PR.
- One model on the card: stop whatever else uses the GPU first.

## Updating the pins

### A new checkpoint commit

Set `MODEL_REV` (all 40 characters) and a new `MODEL_DIR` in `recipe.env`, then rebuild `SHA256SUMS` (the drafter:
`DRAFT_REV`, `DRAFT_DIR`, `DRAFT_SHA256SUMS`, the same way). A large file's sha256 is Hugging Face's own LFS record. A
small file is stored in git, whose ids are SHA-1, so it is downloaded and hashed:

```bash
REPO=meta-models/Muse-Glimmer-1.5-30B-NVFP4 REV=<the new commit>
curl -fsS --proto '=https' "https://huggingface.co/api/models/$REPO/tree/$REV?recursive=true" -o tree.json
python3 -c 'import json; [print(f["lfs"]["oid"] + "  " + f["path"]) for f in json.load(open("tree.json")) if f.get("lfs")]' > lfs.txt
python3 -c 'import json; [print(f["path"]) for f in json.load(open("tree.json")) if f["type"] == "file" and not f.get("lfs") and f["path"] != ".gitattributes"]' |
  while read -r f; do curl -fsSL --proto '=https' "https://huggingface.co/$REPO/resolve/$REV/$f" | sha256sum | sed "s|-\$|$f|"; done > small.txt
LC_ALL=C sort -k2 lfs.txt small.txt > SHA256SUMS
rm tree.json lfs.txt small.txt
```

Read the diff of `SHA256SUMS` and the model card's changes, then `./fetch.sh` and `./start.sh`.

### A new vLLM build

For a new nightly (or a release that includes the PR, which then needs no `muse_glimmer.py` at all):

```bash
docker pull vllm/vllm-openai:<tag>
docker image inspect --format '{{index .RepoDigests 0}}' vllm/vllm-openai:<tag>     # BASE_IMAGE
docker image inspect --format '{{range .RootFS.Layers}}{{println .}}{{end}}' vllm/vllm-openai:<tag> \
  | grep . | sha256sum                                                                   # BASE_LAYERS_SHA256
```

Check that main's `muse_glimmer.py` at the new build's commit is still the one the PR branched from; if it moved, the
PR's file no longer applies as is. For a new PR commit, set `PR_COMMIT` and `PR_FILE_SHA256` (and `IMAGE`), and read
the file's diff first. Then `./build-image.sh`, `./start.sh`, `./check.sh`, and re-measure before trusting the
numbers above.

## Files

| | |
|---|---|
| `recipe.env` | every setting, with what it does |
| `SHA256SUMS`, `DRAFT_SHA256SUMS` | the checkpoint's and the drafter's files and their sha256: the download list and the proof |
| `common.sh` | reads and checks the settings; sourced by the scripts |
| `fetch.sh` | downloads and checks the weights |
| `build-image.sh`, `image/Dockerfile` | build the engine image from the pinned base and the PR's file |
| `start.sh` | checks the image and weights, starts the container, waits |
| `stop.sh` | stops this recipe's container |
| `check.sh`, `tools/check.py` | the smoke test |

## License

Apache-2.0 for this repository. The model is Meta's, under Apache-2.0 with the Muse Glimmer 1.5 Usage Policy; vLLM is
Apache-2.0.
