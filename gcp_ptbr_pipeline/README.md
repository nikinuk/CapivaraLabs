# Pipeline DataTrove PT-BR (20B Tokens) em GKE + KubeRay

Pipeline distribuído pronto para gerar **`train.bin` (20B tokens, ~40 GB)**, **`val.bin` (200M tokens, ~400 MB)** e **`anneal.bin` (2B tokens, ~4 GB)** em formato raw `uint16` (`<H`), a partir das 5 fontes do Hugging Face Hub + arquivos `.txt` do `DS_STJ`.

## Estrutura dos Arquivos

- `config.py`: perfis (`demo` / `medio` / `completo`), `FONTES`, `FATIAS`, `PESOS_ANNEAL`, `PT_STOP_WORDS` (corrigindo o default em inglês do `GopherQualityFilter`) e URIs GCS.
- `custom_steps.py`:
  - `TxtReader`: lê `.txt` (UTF-8 com fallback `cp1252`) diretamente do GCS ou disco local.
  - `CharAndDomainFilter` e `PTBRC4QualityFilter`: filtros PT-BR usando `STOP_WORDS`, `AVISOS` e `TERMINAIS`.
  - `BrazilianPIIFormatter`: anonimiza e-mail, IPv4, CNPJ, CPF (com validação de dígitos) e telefone BR, registrando contadores no `stats.json`.
  - `BenchmarkDecontaminationFilter`: descontaminação por 13-gramas sobre `ENEM`, `BLUEX` e `OAB`.
  - `DeterministicSplitFilter`: split `train`/`val` por hash `blake2b` em passada única (zero vazamento).
  - `GCSDocumentTokenizer`: subclasse de `DocumentTokenizer` que baixa `tokenizer.json` de `gs://` para o Local SSD do pod.
  - `WeightedBinMerger`: combina os `.ds` das fatias respeitando `FATIAS`, `PESOS_ANNEAL` e `max_epocas=4`, gravando `train.bin`, `val.bin`, `anneal.bin` + `*_meta.json` (SHA-256 + `tokenizer_sha`).
- `train_tokenizer.py`: treina tokenizer ByteLevel BPE (`vocab_size=32_000`, `<pad>`, `<unk>`, `<eos>`), calcula fertilidade por fatia e salva `tokenizer.json` em `ROOT`.
- `report.py`: gera `DATASHEET.md` (Seção 18), `data_manifest.json` (Seção 17), `pipeline/relatorios/estatisticas.json` e `treino_snippet.txt` (Seção 20) 100% compatíveis com `Transformer_PTBR_1B_A100_40GB.ipynb`.
- `run_pipeline.py`: orquestrador CLI por etapa (`clean`, `dedup`, `split`, `tokenizer`, `tokenize`, `merge`, `report` ou `all`).
- `infra/`: `Dockerfile`, `setup_gke_kuberay.sh` e `raycluster.yaml`.

---

## Passo 1 — Subir os `.txt` do `DS_STJ` para o GCS

### Opção A: Upload direto dos `.txt` (recomendado até ~50 mil arquivos)
```bash
gcloud storage cp -r "/caminho/DS_STJ/DECISAO" "gs://${BUCKET_NAME}/raw/DS_STJ/DECISAO"
gcloud storage cp -r "/caminho/DS_STJ/ACORDAO" "gs://${BUCKET_NAME}/raw/DS_STJ/ACORDAO"
```
Nesse caso use `--stj-format txt` (padrão).

### Opção B: Empacotar antes em `.jsonl.gz` (recomendado se houver >100 mil `.txt` pequenos)
Evita dezenas de milhares de requisições de API individuais ao GCS:
```python
from gcp_ptbr_pipeline.custom_steps import pack_local_txt_folder_to_jsonl

pack_local_txt_folder_to_jsonl("DS_STJ/DECISAO", "stj_packed/DECISAO")
pack_local_txt_folder_to_jsonl("DS_STJ/ACORDAO", "stj_packed/ACORDAO")
```
Depois suba `stj_packed/` para `gs://${BUCKET_NAME}/raw/DS_STJ/` e rode o pipeline com `--stj-format jsonl`.

---

## Passo 2 — Provisionar GKE + KubeRay

```bash
export PROJECT_ID="seu-projeto-gcp"
export REGION="us-central1"
export ZONE="us-central1-a"
export BUCKET_NAME="capivara-labs-datatrove"
export HF_TOKEN="hf_seu_token"

bash gcp_ptbr_pipeline/infra/setup_gke_kuberay.sh
```

O cluster sobe com:
- **Head (`n2-standard-8`)**: coordenação e Dashboard Ray (`:8265`).
- **Workers Spot (`n2-standard-32`, autoscaling 0→16, Local SSD 375 GB)**: paralelizam limpeza, MinHash S1/S2/S4, split e tokenização. Se uma VM Spot sofrer preempção, o `RayPipelineExecutor` ressubmete o rank e o `skip_completed=True` no GCS evita retrabalho.
- **Worker High-Memory On-Demand (`n2-highmem-16`, 128 GB RAM + Local SSD 375 GB, autoscaling 0→1)**: dedicado exclusivamente ao MinHash Stage 3 (`MinhashDedupCluster`), treino do tokenizer e `WeightedBinMerger` (onde `train.bin` de 40 GB é montado em SSD NVMe antes do upload para o GCS).

---

## Passo 3 — Submeter o Job de 20 Bilhões de Tokens

Abra port-forward para o dashboard do Ray Head:
```bash
kubectl -n datatrove port-forward svc/datatrove-ptbr-20b-head-svc 8265:8265
```

Submeta o pipeline completo (ou etapa por etapa para inspecionar os `stats.json` entre fases):
```bash
ray job submit --address http://127.0.0.1:8265 -- \
  python -m gcp_ptbr_pipeline.run_pipeline \
    --stage all \
    --mode completo \
    --executor ray \
    --bucket "gs://${BUCKET_NAME}" \
    --raw-stj "gs://${BUCKET_NAME}/raw" \
    --run-name datasets_ptbr_20b_mix_v1 \
    --stj-format txt
```

> **Dica de produção:** para a primeira corrida de 20B, rode `--stage clean` → verifique `gs://${BUCKET_NAME}/datasets_ptbr_20b_mix_v1/logs/01_limpo/*/stats.json` → depois `--stage dedup` → `--stage split` → `--stage tokenizer` → `--stage tokenize` → `--stage merge` → `--stage report`. Como cada etapa grava `completions/` no GCS, reexecuções retomam exatamente de onde pararam.

---

## Passo 4 — Carregando `train.bin`, `val.bin` e `anneal.bin` no Treino

Os três arquivos são arrays contíguos `uint16` little-endian sem cabeçalho (com `<|endoftext|>` separando documentos), prontos para `np.memmap`:

```python
import json
import numpy as np

train_tokens = np.memmap("train.bin", dtype=np.uint16, mode="r")
val_tokens = np.memmap("val.bin", dtype=np.uint16, mode="r")
anneal_tokens = np.memmap("anneal.bin", dtype=np.uint16, mode="r")

manifest = json.load(open("train.bin.manifest.json"))
print(len(train_tokens), manifest["slices"])
```

## Passo 5 — Encerrar Custos Após Concluir

Os node pools `cpu-spot` e `highmem` escalam automaticamente para **0 nós** após 3 minutos ociosos. Ao finalizar a preparação do dataset, apague o RayCluster (ou o cluster GKE) mantendo apenas o bucket GCS:
```bash
kubectl delete raycluster datatrove-ptbr-20b -n datatrove
# Opcional: apagar o cluster GKE inteiro
gcloud container clusters delete "${CLUSTER_NAME}" --zone="${ZONE}"
```
