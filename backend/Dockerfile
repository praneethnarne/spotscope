FROM python:3.12-slim
WORKDIR /app
COPY backend/requirements.txt backend/service-requirements.txt ./
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt -r service-requirements.txt
COPY backend/src ./backend/src
RUN useradd --create-home app
USER app
# mount or copy the chosen results/runs/<run> folder (weights are not in git) and set RUN_DIR
ENV RUN_DIR=/models/run
EXPOSE 8000
CMD ["uvicorn", "service.main:app", "--app-dir", "backend/src", "--host", "0.0.0.0", "--port", "8000"]
