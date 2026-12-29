# GPU image for the HTTP/WebSocket service (run with: docker run --gpus all -p 8000:8000 ...)
# NOTE: written for convenience, not yet built or tested by the author of this package.
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY badminton_analytics ./badminton_analytics
RUN pip install --no-cache-dir ".[server,video]"
# the person detector runs on ONNX Runtime: the GPU build replaces the CPU one (they share one module name)
RUN pip uninstall -y onnxruntime && pip install --no-cache-dir "onnxruntime-gpu>=1.20"
# bake the weights into the image (or mount them and set BADMINTON_WEIGHTS)
COPY weights ./weights
ENV BADMINTON_WEIGHTS=/app/weights
EXPOSE 8000
CMD ["badminton-analytics", "serve", "--host", "0.0.0.0", "--port", "8000", "--samples", "/samples"]
