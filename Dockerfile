# Python base image

# slim means it's a smaller version of the Python image without many unnecessary system packages.

FROM python:3.12-slim

# Prevent Python from creating .pyc files

ENV PYTHONDONTWRITEBYTECODE=1

# Make Python output appear immediately in Docker logs

ENV PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app

# Install system dependencies required by some ML packages
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency file first
# This allows Docker to cache the dependency installation layer
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY app ./app
COPY models ./models
COPY data ./data
COPY frontend.py .
COPY notebooks ./notebooks

# Expose FastAPI and Streamlit ports
EXPOSE 8000
EXPOSE 8501

# Start both FastAPI and Streamlit
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port 8000 & streamlit run frontend.py --server.address=0.0.0.0 --server.port=8501"]