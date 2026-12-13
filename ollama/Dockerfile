# Ollama with the Stratum Mark watermark.
#
# Ollama serves every GGUF model through a llama-server subprocess built from a
# pinned llama.cpp release plus Ollama's compat patch. This image rebuilds that
# llama-server (and the two libraries the patch touches) from the same sources
# with the Stratum Mark patch on top, and swaps them into the official image.
# Everything else (the ollama binary, GPU backends, model store) stays as shipped.
#
#   docker build -f ollama/Dockerfile -t stratum-mark-ollama .
#   docker run -v ollama:/root/.ollama -v $PWD/key.json:/keys/key.json:ro \
#     -e LLAMA_ARG_WATERMARK_KEY=/keys/key.json -p 11434:11434 stratum-mark-ollama
ARG OLLAMA_VERSION=0.40.22

FROM ubuntu:24.04 AS build
ARG OLLAMA_VERSION
RUN apt-get update && apt-get install -y --no-install-recommends \
      cmake g++ make git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN git -c advice.detachedHead=false clone --depth 1 --branch "v${OLLAMA_VERSION}" \
      https://github.com/ollama/ollama.git ollama \
 && git -c advice.detachedHead=false clone --depth 1 --branch "$(tr -d '[:space:]' < ollama/LLAMA_CPP_VERSION)" \
      https://github.com/ggml-org/llama.cpp.git llama.cpp \
 && cd llama.cpp && for p in ../ollama/llama/compat/*.patch; do git apply "$p"; done
COPY core stratum-mark/core
COPY llama-sampler stratum-mark/llama-sampler
RUN cd llama.cpp && git apply /src/stratum-mark/llama-sampler/patches/0001-common-server-stratum-mark-watermark-sampler.patch
# Same preset Ollama uses for its CPU payload; the compat patch is already applied above.
RUN cmake -S ollama/llama/server --preset cpu \
      -DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=/src/llama.cpp \
      -DOLLAMA_LLAMA_CPP_SKIP_COMPAT_PATCH=ON \
      -DLLAMA_STRATUM_MARK=ON -DSTRATUM_MARK_DIR=/src/stratum-mark \
 && cmake --build ollama/build/llama-server-cpu -j"$(nproc)" --target llama-server
# Tokenizer shim for the detector CLI, linked against Ollama's libllama at runtime.
RUN B=ollama/build/llama-server-cpu && S=/src/stratum-mark \
 && I="-I$S/core/include -I$S/llama-sampler/include -I/src/llama.cpp/include -I/src/llama.cpp/ggml/include" \
 && mkdir -p /out/obj && cd /out/obj \
 && gcc -O2 -fPIC -c $S/core/src/sm_crypto.c $S/core/src/sm_kgw.c $S/core/src/sm_gumbel.c $S/llama-sampler/src/sm_tok.c $I \
 && g++ -O2 -fPIC -std=c++17 -c $S/llama-sampler/src/sm_llama_sampler.cpp $I \
 && cd /src && L=$(dirname "$(find $B -name 'libllama.so*' -type f | head -1)") \
 && g++ -shared -o /out/libstratum_mark_llama.so /out/obj/*.o -L"$L" -lllama -Wl,-rpath,'$ORIGIN' \
 && rm -rf /out/obj \
 && for f in llama-server libllama-server-impl.so libllama-common.so.*.*.*; do \
      cp "$(find $B -name "$f" -type f | head -1)" /out/; done \
 && ls -la /out

FROM ollama/ollama:${OLLAMA_VERSION}
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-reportlab \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/llama-server /out/libllama-server-impl.so /usr/lib/ollama/
COPY --from=build /out/libllama-common.so.* /tmp/sm/
COPY --from=build /out/libstratum_mark_llama.so /usr/lib/ollama/
RUN set -e; f=$(ls /tmp/sm/); test -e "/usr/lib/ollama/$f" \
 || { echo "libllama-common $f does not match the image; check OLLAMA_VERSION" >&2; exit 1; }; \
    mv /tmp/sm/"$f" /usr/lib/ollama/ && rm -rf /tmp/sm
COPY detector-py/src/stratum_mark /usr/local/lib/python3.12/dist-packages/stratum_mark
COPY evidence/src/stratum_mark_evidence /usr/local/lib/python3.12/dist-packages/stratum_mark_evidence
RUN for c in stratum-mark:stratum_mark stratum-mark-evidence:stratum_mark_evidence; do \
      printf '#!/usr/bin/python3\nimport sys\nfrom %s.cli import main\nsys.exit(main())\n' "${c#*:}" \
        > "/usr/local/bin/${c%%:*}" && chmod +x "/usr/local/bin/${c%%:*}"; done \
 && find /usr/local/lib/python3.12/dist-packages -name __pycache__ -prune -exec rm -rf {} +
ENV STRATUM_MARK_LLAMA_LIB=/usr/lib/ollama/libstratum_mark_llama.so
LABEL org.opencontainers.image.title="stratum-mark-ollama" \
      org.opencontainers.image.description="Ollama with the Stratum Mark KGW text watermark in its llama-server runner"
