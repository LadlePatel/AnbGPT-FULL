# Use official Python image
FROM python:3.13.5-slim

# Set working directory
WORKDIR /app

# Copy project files
COPY requirements.txt .
COPY api ./api
COPY .env .

# Install Python dependencies
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Expose Flask port
EXPOSE 8080

# Run the Flask app
CMD ["python", "api/main.py"]
