# Heat Refuge Project: static site + prediction API in one container (CPU only).
#   docker build -t heat-refuge-lab . && docker run -p 8080:8080 heat-refuge-lab
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    TORCH_HOME=/app/.torch \
    HF_HOME=/app/.hf \
    TORCH_THREADS=2

WORKDIR /app

# CPU-only PyTorch keeps the image several times smaller than the default CUDA build.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.11.0 torchvision==0.26.0
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the ImageNet ResNet50 weights into the image so the first prediction needs no download.
RUN python -c "from torchvision.models import resnet50, ResNet50_Weights; resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)"
# Same for the UperNet-ConvNeXt segmentation model (~0.33 GB), then never call Hugging Face at run time.
RUN python -c "from transformers import AutoImageProcessor as P, AutoModelForSemanticSegmentation as M; \
    P.from_pretrained('openmmlab/upernet-convnext-small'); M.from_pretrained('openmmlab/upernet-convnext-small')"
ENV HF_HUB_OFFLINE=1

COPY server.py inference.py ./
COPY models ./models
COPY static ./static

RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8080
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT}"]
