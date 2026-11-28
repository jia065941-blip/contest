FROM python:3.11-slim-trixie

USER root

# 时区设置
RUN apt-get update && apt-get install -y --no-install-recommends tzdata && \
    ln -fs /usr/share/zoneinfo/Asia/Shanghai /etc/localtime && \
    echo "Asia/Shanghai" > /etc/timezone && \
    rm -rf /var/lib/apt/lists/*

# 设置环境变量
ENV TZ=Asia/Shanghai
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# 先装依赖，利用缓存
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple

# Linux 原生运行库。
COPY libUtils.so /usr/lib/
RUN ldconfig /usr/local/lib

# 复制项目代码
COPY . .

ENTRYPOINT ["python", "run_competition.py"]
CMD ["--config", "run_competition_config.yaml"]
