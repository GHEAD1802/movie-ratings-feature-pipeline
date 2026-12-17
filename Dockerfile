FROM python:3.12-slim
WORKDIR /app
COPY . .
CMD ["sh", "-c", "python src/pipeline.py && python -m unittest discover -s tests -v"]
