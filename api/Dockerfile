# Build from the repository root:
#   docker build -f api/Dockerfile -t stratum-mark-api .
#   docker run -p 8080:8080 -e SM_MASTER_KEY=... -v $PWD/data:/data -v $PWD/tokenizers:/tokenizers:ro stratum-mark-api
FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends cmake g++ make && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt ./
COPY core core
COPY llama-sampler llama-sampler
COPY third_party/llama.cpp third_party/llama.cpp
# portable x86-64 build (no -march=native in an image), CPU only, shared libs, no OpenMP
# (only the vocabulary is used, and the slim runtime image has no libgomp)
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSM_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=ON \
      -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
 && cmake --build build -j"$(nproc)" --target stratum_mark_llama \
 && mkdir -p /out/lib && find build -name '*.so*' -exec cp -P {} /out/lib/ \;
COPY detector-py detector-py
COPY api api
RUN pip wheel --no-deps -w /out/wheels ./detector-py ./api

FROM python:3.12-slim
RUN useradd -r -u 10001 sm && mkdir -p /data && chown sm /data
COPY --from=build /out/lib /opt/stratum-mark/lib
COPY --from=build /out/wheels /tmp/wheels
RUN pip install --no-cache-dir /tmp/wheels/*.whl && rm -rf /tmp/wheels
ENV LD_LIBRARY_PATH=/opt/stratum-mark/lib \
    STRATUM_MARK_LLAMA_LIB=/opt/stratum-mark/lib/libstratum_mark_llama.so \
    SM_DB_PATH=/data/stratum_mark.db \
    SM_TOKENIZERS=/tokenizers
USER sm
EXPOSE 8080
# --no-access-log: paths and status codes only would be fine, but keep logs minimal by default
CMD ["uvicorn", "--factory", "stratum_mark_api.app:app_factory", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]
