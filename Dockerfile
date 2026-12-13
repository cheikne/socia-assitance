FROM python:3.12-slim

# onnxruntime/torch CPU wheels dynamically link against libgomp at import
# time; python:3.12-slim doesn't pull it in as a transitive dependency of
# anything else in this image.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# Plain `pip install torch` resolves to the CUDA-bundled Linux wheel even
# with no GPU present on this VPS — installing from the CPU-only index
# first means the subsequent `pip install -r requirements.txt` sees the
# pins already satisfied and doesn't re-resolve them.
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.13.0 torchaudio==2.11.0 \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

RUN chmod +x docker-entrypoint.sh

EXPOSE 8000

ENTRYPOINT ["./docker-entrypoint.sh"]
