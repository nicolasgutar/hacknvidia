# Use a slim Python image for a smaller container, 3.9 is stable and well-supported
FROM python:3.9-slim

# Set environment variables
ENV PYTHONUNBUFFERED 1
# Cloud Run injects a PORT environment variable, which your app should listen on
ENV PORT 8080
EXPOSE $PORT

# Set the working directory
WORKDIR /app

# Install system dependencies needed by PyTorch/HuggingFace if any, and set up virtual environment
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
# Using --no-cache-dir speeds up build and reduces image size
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Command to run the application using Uvicorn
# 'app:app' refers to the FastAPI application instance named 'app' inside 'app.py'
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
