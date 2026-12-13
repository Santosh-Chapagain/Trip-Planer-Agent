FROM python:3.13-slim

WORKDIR /app

# Show logs in the terminal right away
ENV PYTHONUNBUFFERED=1

# Install packages first, so Docker can reuse this step when only the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Run as a normal user instead of root
RUN useradd appuser
USER appuser

EXPOSE 8000

# Render sets PORT itself. Locally, and with docker compose, it is 8000.
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
