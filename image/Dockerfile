# Upstream vLLM with Meta's Muse Glimmer 1.5 changes (vllm-project/vllm PR #75696, still a draft), built by
# build-image.sh, which checks every input's hash first.
#   BASE             vLLM's own nightly image for main at bbeefbde (2026-12-18), by digest.
#   muse_glimmer.py  the PR's one changed file, at its head commit 9a768a06. The PR branched from main at 0baddc70,
#                    and main's muse_glimmer.py is byte-identical at 0baddc70 and bbeefbde, so this image is exactly
#                    the PR applied to bbeefbde: nothing else in vLLM is touched and nothing is compiled.
ARG BASE
FROM ${BASE}
ARG TARGET
COPY muse_glimmer.py ${TARGET}
# Prove the copy is the file Python imports, and that it loads against this vLLM.
RUN python3 -c "import vllm.model_executor.models.muse_glimmer as m, sys; print('loaded', m.__file__); \
sys.exit(m.__file__ != '${TARGET}')"
# No plugins: nothing outside vLLM loads into the server.
ENV VLLM_PLUGINS=""
