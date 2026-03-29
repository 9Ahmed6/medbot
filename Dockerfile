FROM python:3.11-slim

# 1. Environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    OMP_NUM_THREADS=1 \
    PORT=7860

WORKDIR /app

# 2. Critical System Dependencies
# Added git (for some PEFT installs) and g++ (for building some C++ extensions)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    git \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# 3. Install Python requirements
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# 4. Copy application code
COPY . .

# 5. Fix Permissions (Hugging Face runs as user ID 1000)
RUN chmod -R 777 /app

# 6. Hugging Face uses port 7860 by default
EXPOSE 7860

# 7. Use Gunicorn for stability and long timeouts (model loading takes time)
CMD ["gunicorn", "-b", "0.0.0.0:7860", "--timeout", "1200", "app:app"]
