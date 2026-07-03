# CPU image sufficient for the smoke test, tests, and paper build.
# For GPU training, start from an nvidia/cuda base and add mamba-ssm/causal-conv1d.
FROM python:3.10-slim

WORKDIR /workspace
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt pytest

COPY . .

# Default: run the end-to-end smoke test (no GPU/dataset needed).
CMD ["python", "scripts/smoke_test.py"]
