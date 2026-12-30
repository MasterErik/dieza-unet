# Training image for Vertex AI Custom Jobs (single A100 / H100, CUDA 12.4).
# Built by `python scripts/vertex_submit.py build-image ...` via Cloud Build (docker/vertex/cloudbuild.yaml).
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /workspace/dieza-unet

COPY pyproject.toml README.md ./
COPY src ./src
COPY assets ./assets

# Pin the preinstalled CUDA torch/torchvision so pip never swaps them for other builds.
RUN python -c "import torch, torchvision; print(f'torch=={torch.__version__}'); print(f'torchvision=={torchvision.__version__}')" > /tmp/constraints.txt \
    && pip install -c /tmp/constraints.txt -e ".[train,data,vertex]" onnxconverter-common \
    && python -c "import dieza_unet_v7.data, onnxruntime, verovio; from google.cloud import storage; from dieza_unet_v7.data.svg_renderer import resolve_font_dirs; assert resolve_font_dirs(), 'No vendored TTF fonts!'; print('dieza-unet-v7 image OK')"

COPY configs ./configs
COPY scripts ./scripts

ENTRYPOINT ["python", "scripts/vertex_entry.py"]
