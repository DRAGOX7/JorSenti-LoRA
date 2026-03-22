# 1. Base Image
FROM python:3.9-slim

# 2. Set the working directory
WORKDIR /app

# 3. Copy requirements first
COPY requirements.txt .

# 4. FORCE the lightweight CPU version of PyTorch first
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# 5. Install the rest of the dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 6. Copy the rest of your project
COPY . .

# 7. Expose the port
EXPOSE 8501

# 8. Start the server
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]