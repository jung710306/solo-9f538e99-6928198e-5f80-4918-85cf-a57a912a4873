# 双端 Top-K 传感器标定训练系统：协调端与两个 worker 共用同一镜像，
# 由 docker-compose 用不同 command / 环境变量区分角色。
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

# 先装依赖（利用层缓存）
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

# 再拷贝源码与自测脚本
COPY app /app/app
COPY scripts /app/scripts
COPY tests /app/tests

EXPOSE 8000

# 默认角色为协调端；worker 服务在 compose 中覆盖 command 与 SCT_WORKER_ID。
CMD ["uvicorn", "app.coordinator:app", "--host", "0.0.0.0", "--port", "8000"]
