# ModelCage strace runner. Classifier models are mounted read-only at run time. Build with: python -m modelcage.analysis setup
# Base image and OS packages match the pretrained research release (DynaHug). Deliberate differences:
#  * uv is pinned; the 7.6 GB locked environment lives in a Docker volume (dynahug-venv).
#  * bytecode is precompiled, because the sandbox root is read-only and the reference
#    traces come from a warm container.
#  * inference.py/utils.py sit at the project root. Upstream's src/inference.py
#    fails with "No module named 'utils'", and the training traces match this layout.
FROM python:3.10.12-slim
RUN apt-get update \
    && apt-get install -y strace git tmux netcat-traditional zsh \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.9.2
WORKDIR /usr/src/app
ENV UV_SYSTEM_PYTHON=1
COPY . /usr/src/app/
RUN mv classifier /opt/dynahug && mkdir -p .venv /opt/dynahug/models /opt/modelcage/models \
    && (python -m compileall -q /usr/local/lib/python3.10 utils.py || true)
CMD ["/bin/bash"]
