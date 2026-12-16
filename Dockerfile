FROM python:3.14-slim
ENV PYTHONUTF8=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HOME=/home/user
RUN useradd -m -u 1000 user && mkdir /app && chown user:user /app
WORKDIR /app
COPY application/requirements.txt /tmp/requirements.txt
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu" && \
    pip install -r /tmp/requirements.txt && pip check
USER user
COPY --chown=user:user launch_intentbot.py ./
COPY --chown=user:user application/model_sha256.json application/
RUN python launch_intentbot.py --models-only
COPY --chown=user:user application/ application/
COPY --chown=user:user source_code/ source_code/
ENV INTENTBOT_HOSTED=1 HF_HUB_OFFLINE=1
EXPOSE 7860
CMD ["python", "launch_intentbot.py", "--hosted"]
