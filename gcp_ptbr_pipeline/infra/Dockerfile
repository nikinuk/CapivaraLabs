# Imagem Linux otimizada para DataTrove + GCS + KubeRay (Python 3.12)
# Build a partir da raiz do repositório datatrove:
#   docker build -f gcp_ptbr_pipeline/infra/Dockerfile -t <IMAGE_URI> .
FROM rayproject/ray:2.40.0-py312

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    libmagic1 \
    && rm -rf /var/lib/apt/lists/*

USER ray
WORKDIR /app

# Instala DataTrove com extras io + processing + gcsfs (GCS) + spacy (word tokenizer PT-BR)
# Mantém a versão do Ray da imagem base para garantir compatibilidade com o KubeRay Operator.
COPY --chown=ray:users pyproject.toml README.md ./
COPY --chown=ray:users src ./src
COPY --chown=ray:users gcp_ptbr_pipeline ./gcp_ptbr_pipeline

# Remove cupy legado (compilado contra NumPy 1.x na imagem base Ray; nós são CPU-only)
# e garante NumPy 2.x + SciPy/Brotli/filelock compatíveis + smoke test em tempo de build.
RUN pip list --format=freeze | grep -i '^cupy' | cut -d= -f1 | xargs -r pip uninstall -y || true \
    && rm -rf /home/ray/anaconda3/lib/python3.12/site-packages/cupy* /home/ray/anaconda3/lib/python3.12/site-packages/cupyx* \
    && pip install --no-cache-dir -e ".[io,processing]" \
    "numpy>=2.0.0,<2.3" \
    "scipy>=1.14.0" \
    "gcsfs>=2024.6.0" \
    "spacy>=3.8,<4" \
    "tokenizers>=0.20.0" \
    && pip install --no-cache-dir --upgrade --force-reinstall --no-deps \
    "Brotli>=1.2.0" \
    "filelock>=3.16.0" \
    && python -c "import brotli, spacy, gcsfs, datasets, fasttext, ftfy, tokenizers; brotli.Decompressor().process(b'', output_buffer_limit=1024); from datatrove.utils.text import split_into_words; assert len(split_into_words('Acórdão do Superior Tribunal de Justiça.', 'por')) >= 5; print('DOCKER SMOKE TEST OK')"

# Diretórios de cache em Local SSD (montado em /mnt/ssd no GKE)
ENV HF_HOME=/mnt/ssd/hf_cache \
    HF_DATASETS_CACHE=/mnt/ssd/hf_cache/datasets \
    DATATROVE_CACHE_DIR=/mnt/ssd/datatrove_cache \
    LOCAL_SCRATCH_DIR=/mnt/ssd/datatrove \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1
