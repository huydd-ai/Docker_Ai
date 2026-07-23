FROM vllm/vllm-openai:v0.22.1

RUN pip install -U huggingface_hub

ENV MODEL_DIR=/model
RUN mkdir -p $MODEL_DIR

# Bake weights at build time. Rule §5 forbids runtime network calls,
# so the model must be present in the image before the container starts.
RUN hf download LiquidAI/LFM2.5-1.2B-Instruct --local-dir $MODEL_DIR

EXPOSE 8000
