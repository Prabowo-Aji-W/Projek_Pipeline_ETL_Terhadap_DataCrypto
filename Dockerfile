FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends cron git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.tx[t] requirements.loc[k] ./
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r $([ -f requirements.lock ] && echo requirements.lock || echo requirements.txt)
COPY . .
RUN crontab crontab.txt
CMD ["cron", "-f"]
