# llama-server with the Stratum Mark watermark, plus the stratum-mark CLI (keygen, detect).
#
# Build from the repository root:
#   docker build -f server/Dockerfile -t stratum-mark-server .
#
# Serve (OpenAI-compatible API on :8080, every completion watermarked):
#   docker run -p 8080:8080 -v $PWD/models:/models:ro -v $PWD/keys:/keys:ro \
#     stratum-mark-server -m /models/model.gguf --watermark-key /keys/key.json
#
# CLI:
#   docker run --rm -v $PWD:/work stratum-mark-server stratum-mark keygen --out /work/key.json
#   docker run --rm -v $PWD:/work -v $PWD/models:/models:ro stratum-mark-server \
#     stratum-mark detect --key-file /work/key.json --model-gguf /models/model.gguf --text /work/answer.txt

FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends cmake g++ make git \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY third_party/llama.cpp llama.cpp
COPY core stratum-mark/core
COPY llama-sampler stratum-mark/llama-sampler
RUN cd llama.cpp && git apply /src/stratum-mark/llama-sampler/patches/0001-common-server-stratum-mark-watermark-sampler.patch
# Portable x86-64/arm64 build: every CPU variant is built and the best one is loaded at runtime.
RUN cmake -S llama.cpp -B build -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_STRATUM_MARK=ON -DSTRATUM_MARK_DIR=/src/stratum-mark \
      -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DBUILD_SHARED_LIBS=ON \
      -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
 && cmake --build build -j"$(nproc)" --target llama-server
# Tokenizer shim for the Python CLI, linked against the libllama built above.
RUN S=/src/stratum-mark && I="-I$S/core/include -I$S/llama-sampler/include -Illama.cpp/include -Illama.cpp/ggml/include" \
 && gcc -O2 -fPIC -c $S/core/src/sm_crypto.c $S/core/src/sm_kgw.c $S/core/src/sm_gumbel.c $S/llama-sampler/src/sm_tok.c $I \
 && g++ -O2 -fPIC -std=c++17 -c $S/llama-sampler/src/sm_llama_sampler.cpp $I \
 && g++ -shared -o build/bin/libstratum_mark_llama.so *.o -Lbuild/bin -lllama -Wl,-rpath,'$ORIGIN' \
 && mkdir -p /out && cp -P build/bin/llama-server build/bin/*.so* /out/
COPY detector-py detector-py
COPY evidence evidence
RUN pip wheel --no-deps -w /wheels ./detector-py ./evidence

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
 && rm -rf /var/lib/apt/lists/* && useradd -r -u 10001 sm
COPY --from=build /out /opt/stratum-mark/bin
COPY --from=build /wheels /tmp/wheels
RUN pip install --no-cache-dir /tmp/wheels/*.whl && rm -rf /tmp/wheels
COPY server/entrypoint.sh /usr/local/bin/entrypoint.sh
ENV PATH=/opt/stratum-mark/bin:$PATH \
    LD_LIBRARY_PATH=/opt/stratum-mark/bin \
    STRATUM_MARK_LLAMA_LIB=/opt/stratum-mark/bin/libstratum_mark_llama.so \
    LLAMA_ARG_HOST=0.0.0.0 \
    LLAMA_ARG_PORT=8080
USER sm
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD curl -fsS localhost:8080/health || exit 1
ENTRYPOINT ["entrypoint.sh"]
