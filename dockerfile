FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY  . .
EXPOSE 8000
CMD ["uvicorn","src.api:app", "--host", "0.0.0.0","--port","8000"]


# docker build -t credit-risk-api .
# docker run -p 8000:8000 credit-risk-api