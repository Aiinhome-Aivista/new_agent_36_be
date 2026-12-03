FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Copy requirements first to leverage Docker layer caching
COPY requirements.txt .

# Install PyTorch CPU wheels first (keeps Docker image lightweight, prevents ~4GB CUDA download)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install remaining requirements
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
COPY . .

# Expose port 3036
EXPOSE 3036

# Run Flask app via production WSGI server (1 worker + threads for local ChromaDB & SSE streaming)
CMD ["gunicorn", "--bind", "0.0.0.0:3036", "--workers", "1", "--threads", "8", "--timeout", "300", "run:app"]
