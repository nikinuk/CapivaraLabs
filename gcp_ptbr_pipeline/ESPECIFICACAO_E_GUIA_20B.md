# Especificação Técnica e Guia de Execução — Pipeline DataTrove PT-BR (20B Tokens no GCP)

Este documento consolida a arquitetura, as especificações técnicas validadas no teste `demo` (20M tokens) e o passo a passo operacional completo para executar a preparação do dataset de **20 bilhões de tokens** em **GKE + KubeRay** no Google Cloud Platform (GCP).

---

## 1. Visão Geral da Arquitetura

O pipeline substitui a execução sequencial do Colab por uma arquitetura distribuída baseada em **Hugging Face DataTrove + Ray (`RayPipelineExecutor`) + Google Cloud Storage (`gs://`)**, mantendo **100% de compatibilidade** com os formatos de saída, validações SHA-256, relatórios (`DATASHEET.md`, `data_manifest.json`, `estatisticas.json`) e notebook de treino (`Transformer_PTBR_1B_A100_40GB.ipynb`).

```mermaid
flowchart TD
    A["5 Fontes Hugging Face Hub<br/>(streaming)"] --> C["Etapa 1: clean<br/>(Workers Spot CPU)"]
    B["DS_STJ .txt / .jsonl.gz<br/>(gs://bucket/raw/DS_STJ)"] --> C
    C --> D["Etapa 2: dedup<br/>MinHash LSH 4 estágios (bloco jurídico)<br/>S1/S2/S4 Spot · S3 HighMem"]
    C -->|"web_pt e ref_pt"| E["Etapa 3: split<br/>Descontaminação 13-gramas (ENEM/BLUEX/OAB)<br/>+ Split determinístico train/val (99%/1%)"]
    D -->|"especialista_pt e local"| E
    E --> F["Etapa 4: tokenizer<br/>ByteLevel BPE 32k (&lt;pad&gt;, &lt;unk&gt;, &lt;eos&gt;)<br/>+ Fertilidade (HighMem)"]
    E --> G["Etapa 5: tokenize<br/>GCSDocumentTokenizer + Shuffle NVMe<br/>(Workers Spot CPU)"]
    F --> G
    G --> H["Etapa 6: merge<br/>WeightedBinMerger (HighMem + Local SSD)<br/>train.bin · val.bin · anneal.bin + *_meta.json"]
    H --> I["Etapa 7: report<br/>DATASHEET.md · data_manifest.json<br/>estatisticas.json · treino_snippet.txt"]
```

### Mapa de arquivos do pacote `gcp_ptbr_pipeline/`

| Arquivo | Responsabilidade |
| :--- | :--- |
| `config.py` | Perfis (`demo`/`medio`/`completo`), catálogo `FONTES`, `FATIAS`, `PESOS_ANNEAL`, `STOP_WORDS["por"]` (112 palavras), `PONTUACAO`, `TERMINAIS`, `AVISOS`, `BENCHMARKS`, URIs GCS e `compute_source_doc_limit()`. |
| `custom_steps.py` | Blocos DataTrove customizados: `TxtReader`, `pack_local_txt_folder_to_jsonl`, `CharAndDomainFilter`, `PTBRC4QualityFilter`, `BrazilianPIIFormatter`, `build_benchmark_ngrams_index`, `BenchmarkDecontaminationFilter`, `DeterministicSplitFilter`, `GCSDocumentTokenizer`, `WeightedBinMerger` e `verify_bin_file`. |
| `train_tokenizer.py` | `TrainBPETokenizerStep` / `train_bpe_tokenizer`: treina ByteLevel BPE (32k), valida round-trip em PT-BR, mede fertilidade por fatia e salva `ROOT/tokenizer.json` + `tokenizer_info.json`. |
| `report.py` | `GenerateReportStep` / `generate_datasheet_and_manifest`: agrega todos os `stats.json` do DataTrove e publica `DATASHEET.md`, `data_manifest.json`, `treino_snippet.txt` e `pipeline/relatorios/estatisticas.json`. |
| `run_pipeline.py` | Orquestrador CLI com 7 estágios retomáveis (`clean`, `dedup`, `split`, `tokenizer`, `tokenize`, `merge`, `report` ou `all`) e verificação fail-fast (`_run_checked`). |
| `test_pipeline.py` | Suite de 9 testes unitários e end-to-end locais cobrindo todos os blocos customizados e geração dos `.bin` e relatórios. |
| `infra/Dockerfile` | Imagem Linux baseada em `rayproject/ray:2.40.0-py312` com dependências fixadas e smoke test em tempo de build. |
| `infra/cloudbuild.yaml` | Configuração do Cloud Build para compilar o `Dockerfile` em subpasta. |
| `infra/raycluster.yaml` | Manifesto KubeRay de produção (`completo` — 20B tokens). |
| `infra/raycluster-demo.yaml` | Manifesto KubeRay enxuto (`demo` — 20M tokens). |
| `infra/setup_gke_kuberay.sh` | Script de provisionamento completo (GCS, Artifact Registry, Cloud Build, GKE, Workload Identity, KubeRay Operator e RayCluster). |

---

## 2. Especificações do Pipeline Implementado

### 2.1 Perfis de Escala (`PERFIS`)

| Perfil | `train.bin` | `val.bin` | `anneal.bin` | Docs Tokenizer | Tasks Dedup | Tasks Tokenize (Web / Outras) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `demo` | 20.000.000 (~40 MB) | 200.000 (~0,4 MB) | 2.000.000 (~4 MB) | 20.000 | 4 | 4 / 2 |
| `medio` | 500.000.000 (~1 GB) | 5.000.000 (~10 MB) | 50.000.000 (~100 MB) | 100.000 | 32 | 32 / 8 |
| **`completo`** | **20.000.000.000 (~40 GB)** | **200.000.000 (~400 MB)** | **2.000.000.000 (~4 GB)** | **300.000** | **256** | **256 / 32** |

### 2.2 Fontes de Dados (`FONTES`) e Teto Automático

| Fonte | Origem | Config / Subpath | Campo texto | Categoria | Tasks (`completo`) | Limite (`completo`) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| `wikipedia_pt` | `wikimedia/wikipedia` | `20231101.pt` | `text` | `ref_pt` | 32 | Integral (`-1`) |
| `fineweb2_pt` | `HuggingFaceFW/fineweb-2` | `por_Latn` | `text` | `web_pt` | 512 | **Auto-cap: 41.470.000 docs** (~80.997/task) |
| `LegalPT_dedup` | `eduagarcia/LegalPT_dedup` | `all` | `text` | `especialista_pt` | 32 | Integral (`-1`) |
| `RepoJus` | `andrebadini/repojus` | `default` | `texto_integral` | `especialista_pt` | 32 | Integral (`-1`) |
| `Jurisprudencias_Br` | `celsowm/jurisprudencias_br` | `default` | `ementa` | `especialista_pt` | 16 | Integral (`-1`) |
| `STJ_Decisoes` | GCS `.txt` / `.jsonl.gz` | `DS_STJ/DECISAO` | arquivo inteiro | `local` | 32 | Integral (`-1`) |
| `STJ_Acordaos` | GCS `.txt` / `.jsonl.gz` | `DS_STJ/ACORDAO` | arquivo inteiro | `local` | 32 | Integral (`-1`) |

- **Regra do teto automático em `fineweb2_pt`:** como o subset `por_Latn` do FineWeb-2 possui ~200M docs (~145B tokens, 569 GB), `compute_source_doc_limit()` limita automaticamente a coleta a:
  `ceil(((20B + 200M) * 0.55 + 2B * 0.10) * 2.2 / 600) = 41.470.000 docs` (~29,5B tokens brutos à média real de ~712 tokens/doc), economizando ~70% de tempo e custo. Pode ser desativado com `--no-auto-cap`.

### 2.3 Mistura de Treino, Validação e Annealing (`FATIAS` e `PESOS_ANNEAL`)

| Fatia | Categoria | Peso `train.bin` | Peso `val.bin` | Peso `anneal.bin` | `max_epocas` (`train`/`anneal`) | `max_epocas` (`val`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `web_pt_alta` | `web_pt` | 55% | 55% | 10% | 4 | 1 |
| `especialista_pt` | `especialista_pt` | 30% | 30% | 80% | 4 | 1 |
| `ref_pt` | `ref_pt` | 10% | 10% | 0% | 4 | 1 |
| `local` | `local` | 5% | 5% | 10% | 4 | 1 |

Se alguma fatia atingir seu limite `tokens_unicos * max_epocas`, o algoritmo `compute_token_budgets()` redistribui o déficit proporcionalmente entre as fatias com folga (registrando épocas efetivas no manifesto e no `DATASHEET.md`).

### 2.4 Detalhamento das 7 Etapas

1. **`clean` — Ingestão, normalização e filtros PT-BR**
   - `FTFYFormatter` (correção de encoding/mojibake).
   - `CharAndDomainFilter`: `200 <= len(text) <= 100.000`, filtro opcional `--only-br`, e `language_score >= 0.80` em `web_pt`.
   - `LanguageFilter`: `por_Latn` via `glotlid` com limiar `0.65`.
   - `GopherRepetitionFilter(language="por")`:
     - Web/Ref: limiares padrão (`0.15..0.10` para 5..10-gramas).
     - Jurídico (`especialista_pt` e `local`): limiares calibrados (`0.30..0.20`) para preservar acórdãos e decisões que repetem cabeçalhos/ementas e citações de súmulas.
   - `GopherQualityFilter(language="por", stop_words=PT_STOP_WORDS)`:
     - Usa as **112 stop words em português** (corrigindo o padrão em inglês do DataTrove).
     - No bloco jurídico: `min_doc_words=30`, `max_bullet_lines_ratio=None`, `max_non_alpha_words_ratio=0.60` (evita descartar peças com muitos números de processo e artigos de lei).
   - Apenas em `web_pt`:
     - `PTBRC4QualityFilter(language="por", avisos=AVISOS, terminais=TERMINAIS)`: remove linhas com avisos de cookies, política de privacidade, termos de uso e JavaScript em PT/EN e marcações `[editar]`/`[carece de fontes]`.
     - `FineWebQualityFilter(language="por", stop_chars=TERMINAIS)`.
     - `BrazilianPIIFormatter`: mascara e-mail, IPv4, CNPJ, CPF (com validação de dígitos verificadores) e telefone BR, registrando contadores `pii_*` no `stats.json`.
   - Fontes jurídicas (`especialista_pt` e `local`) são gravadas em `01_limpo/juridico/<categoria>/<fonte>/` para deduplicação conjunta.

2. **`dedup` — Deduplicação MinHash LSH (4 estágios)**
   - Configuração: `112 hashes = 14 buckets × 8 hashes/bucket`, shingles de 5 palavras, `SHA-1` 64-bit, `language="por"`.
   - Deduplica todas as 5 fontes jurídicas juntas (eliminando sobreposição entre `LegalPT_dedup`, `RepoJus`, `Jurisprudencias_Br` e `DS_STJ`) e grava de volta separado em `02_dedup/especialista_pt/` e `02_dedup/local/` via `${categoria}`.
   - `web_pt` não roda MinHash por padrão (`fineweb-2` já vem deduplicado); ative via `--dedup-web` se necessário.

3. **`split` — Descontaminação (13-gramas) e Split Determinístico**
   - Constrói índice único de 13-gramas de palavras sobre `eduagarcia/enem_challenge`, `portuguese-benchmark-datasets/BLUEX` e `eduagarcia/oab_exams`, salvando `benchmark_ngrams.json.gz` e `benchmark_status.json` no GCS.
   - `BenchmarkDecontaminationFilter` remove documentos contaminados (motivo `contaminacao`).
   - `DeterministicSplitFilter` divide em `train` (99%) e `val` (1%) via hash `blake2b` em **passada única** (zero vazamento entre treino e validação).

4. **`tokenizer` — Treino do Tokenizer ByteLevel BPE (32k)**
   - Amostra 300.000 documentos de `03_splits/train/` proporcionalmente aos pesos de `FATIAS`.
   - Treina ByteLevel BPE (`vocab_size=32.000`, `min_frequency=2`, `special_tokens=["<pad>", "<unk>", "<eos>"]`).
   - Valida round-trip em PT-BR, calcula **fertilidade (tokens/palavra por fatia)** e grava `ROOT/tokenizer.json`, `ROOT/tokenizer_config.json` e `pipeline/relatorios/tokenizer_info.json`.

5. **`tokenize` — Tokenização Distribuída (`uint16`)**
   - `GCSDocumentTokenizer` baixa `ROOT/tokenizer.json` para `/mnt/ssd` em cada worker, anexa `<eos>` ao fim de cada documento, embaralha documentos em SSD local e grava shards `.ds` + `.ds.index` (~200 MB cada, `uint16` little-endian `<H`).

6. **`merge` — Mistura Ponderada e Geração dos `.bin`**
   - `WeightedBinMerger` roda em 1 nó HighMem com Local SSD de 375 GB: baixa os `.ds`/`.ds.index` em paralelo, calcula o orçamento respeitando `FATIAS`/`PESOS_ANNEAL` e `max_epocas=4`, intercala blocos alinhados em `<eos>` com I/O 100% sequencial, computa **SHA-256 em streaming** e publica no GCS:
     - `train.bin` + `train_meta.json` + `train.bin.manifest.json`
     - `val.bin` + `val_meta.json` + `val.bin.manifest.json`
     - `anneal.bin` + `anneal_meta.json` + `anneal.bin.manifest.json`

7. **`report` — Documentação e Contrato do Notebook de Treino**
   - Consolida todos os `stats.json` das etapas `01_limpo`, `02_dedup` e `03_splits` e publica:
     - `ROOT/DATASHEET.md` (Seção 18)
     - `ROOT/data_manifest.json` (Seção 17)
     - `ROOT/treino_snippet.txt` (Seção 20 — já com `MAX_STEPS = ceil(train_tokens / 16_384)`)
     - `ROOT/pipeline/relatorios/estatisticas.json`

---

## 3. Especificação da Infraestrutura GCP (`completo` — 20B)

### 3.1 Imagem Docker (`infra/Dockerfile`)
- Base: `rayproject/ray:2.40.0-py312` (alinhada ao KubeRay `rayVersion: "2.40.0"`).
- Correções validadas no teste `demo`:
  - Remoção explícita de `cupy*`/`cupyx*` legados da imagem base (evita conflito NumPy 1.x × `spacy` em nós CPU).
  - Fixação de `numpy>=2.0.0,<2.3`, `scipy>=1.14.0`, `Brotli>=1.2.0` (exigido pelo `httpx2`/`huggingface_hub 2.x`), `filelock>=3.16.0`, `gcsfs>=2024.6.0`, `spacy>=3.8,<4`, `tokenizers>=0.20.0`.
  - Smoke test automático no build validando `brotli`, `spacy`, `gcsfs`, `datasets`, `fasttext`, `ftfy`, `tokenizers` e `split_into_words(..., "por")`.

### 3.2 Topologia do Cluster GKE + KubeRay (`us-central1-a`)

| Node Pool | Máquina GCE | Tipo | Autoscaling | Disco Local | Uso |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `default-pool` (`pool=head`) | `n2-standard-8` (8 vCPU, 32 GB) | On-Demand | 1 fixo | Boot 100 GB | Ray Head, Dashboard `:8265`, KubeRay Operator |
| `cpu-spot` (`pool=cpu-spot`) | `n2-standard-32` (32 vCPU, 128 GB) | **Spot** | **0 → 16** | **1× Local SSD 375 GB** | `clean`, `dedup` S1/S2/S4, `split`, `tokenize` |
| `highmem` (`pool=highmem`) | `n2-highmem-16` (16 vCPU, 128 GB) | On-Demand | **0 → 1** | **1× Local SSD 375 GB** | `dedup` S3 (`72 GB`), `tokenizer`, `merge` (`train.bin` 40 GB) |

- **Autenticação:** Workload Identity (`datatrove-ksa` → `datatrove-gcs-sa` com `roles/storage.objectAdmin` no bucket), sem chaves JSON.
- **Agendamento Ray:** usa apenas `CPU` e `memory` nativos do `PlacementGroup` do DataTrove (sem `resources` customizados que travam `RayTaskManager`).
- **Tempo e custo estimados (calibrados após o `demo` de ~US$ 1,50):**
  - Tempo total (`completo`, 20B tokens): **~2h a 3h30** (com 8–16 nós Spot; com 4 nós Spot, ~4h30–6h30 pelo mesmo custo).
  - Custo total de processamento: **~US$ 20 a US$ 33** em `us-central1`.
  - Armazenamento mensal após limpar `pipeline/` (~45 GB finais): **~US$ 0,90/mês**.

---

## 4. Passo a Passo para Rodar a Versão Completa (20B Tokens)

### Pré-requisitos no Console GCP (faça uma vez antes de começar)
1. **Conferir cotas em `us-central1`** (*IAM & Admin → Quotas & System Limits*):
   - Verifique `N2 CPUs` (precisa de ≥ 24 para Head + HighMem) e `Preemptible N2 CPUs` (512 para 16 nós `n2-standard-32`; se sua cota for menor, ex. 128 ou 256, ajuste `SPOT_MAX_NODES` em `setup_gke_kuberay.sh` e `maxReplicas` em `raycluster.yaml` — ex.: `4` para 128 vCPUs ou `8` para 256 vCPUs).
   - Verifique `Local SSD total storage per region (GB)` (precisa de ≥ `375 * (SPOT_MAX_NODES + 1)` GB).
2. **Criar alerta de orçamento** (*Billing → Budgets & alerts*): crie um alerta para o projeto `capivara-labs` de **US$ 50** (avisos em 40%, 70% e 100%).

---

### Passo 1 — Subir todos os arquivos do `DS_STJ` para o GCS

Se `DS_STJ/DECISAO` e `DS_STJ/ACORDAO` tiverem **até ~50 mil arquivos `.txt`**, suba direto:
```bash
gcloud storage cp -r "/caminho/DS_STJ/DECISAO" "gs://ds-local/raw/DS_STJ/DECISAO"
gcloud storage cp -r "/caminho/DS_STJ/ACORDAO" "gs://ds-local/raw/DS_STJ/ACORDAO"
```

Se houver **mais de 100 mil `.txt` pequenos**, empacote localmente antes para evitar centenas de milhares de chamadas de API ao GCS:
```python
from gcp_ptbr_pipeline.custom_steps import pack_local_txt_folder_to_jsonl

pack_local_txt_folder_to_jsonl("DS_STJ/DECISAO", "stj_packed/DECISAO")
pack_local_txt_folder_to_jsonl("DS_STJ/ACORDAO", "stj_packed/ACORDAO")
```
Depois suba `stj_packed/` para `gs://ds-local/raw/DS_STJ/` e use `--stj-format jsonl` no Passo 4.

---

### Passo 2 — Atualizar código e provisionar o cluster `completo` (no Cloud Shell)

```bash
cd ~/datatrove
git pull

export PROJECT_ID="capivara-labs"
export REGION="us-central1"
export ZONE="us-central1-a"
export BUCKET_NAME="ds-local"
export CLUSTER_PROFILE="completo"
export HF_TOKEN="hf_seu_token_aqui"

bash gcp_ptbr_pipeline/infra/setup_gke_kuberay.sh
```

> **Atenção:** o build da imagem Docker ao final deve exibir `DOCKER SMOKE TEST OK`. O provisionamento completo leva cerca de **10 a 14 minutos**.

---

### Passo 3 — Verificar se o cluster Ray subiu corretamente

```bash
kubectl get pods -n datatrove -w
```
Aguarde `datatrove-ptbr-20b-head-...` atingir `Running (2/2)` e pelo menos 1 worker `cpu-spot` aparecer como `Running` (ou `ContainerCreating`). Pressione `Ctrl+C` para sair do watch.

---

### Passo 4 — Submeter o processamento completo de 20 Bilhões de Tokens

Use um novo `--run-name` (ex.: `datasets_ptbr_20b_mix_v1`) para nunca misturar logs ou `completions/` com a corrida `demo`.

#### Opção A — Comando recomendado com cronômetro por etapa (com `\$` escapado para `ray job submit`)
```bash
HEAD_POD=$(kubectl get pod -n datatrove -l ray.io/node-type=head -o jsonpath='{.items[0].metadata.name}')

kubectl exec -n datatrove "$HEAD_POD" -- \
  ray job submit --address http://127.0.0.1:8265 --no-wait -- bash -c '
  set -e
  for STAGE in clean dedup split tokenizer tokenize merge report; do
    echo "========== INICIANDO ETAPA: \$STAGE (\$(date -u +%H:%M:%S)) =========="
    START=\$SECONDS
    python -m gcp_ptbr_pipeline.run_pipeline \
      --stage "\$STAGE" \
      --mode completo \
      --executor ray \
      --bucket "gs://ds-local" \
      --raw-stj "gs://ds-local/raw" \
      --run-name datasets_ptbr_20b_mix_v1 \
      --stj-format txt
    echo "========== CONCLUÍDA ETAPA: \$STAGE em \$((SECONDS - START))s =========="
  done
'
```

#### Opção B — Comando direto sem `bash -c` (alternativa mais simples)
```bash
HEAD_POD=$(kubectl get pod -n datatrove -l ray.io/node-type=head -o jsonpath='{.items[0].metadata.name}')

kubectl exec -n datatrove "$HEAD_POD" -- \
  ray job submit --address http://127.0.0.1:8265 --no-wait -- \
  python -m gcp_ptbr_pipeline.run_pipeline \
    --stage all \
    --mode completo \
    --executor ray \
    --bucket gs://ds-local \
    --raw-stj gs://ds-local/raw \
    --run-name datasets_ptbr_20b_mix_v1 \
    --stj-format txt
```

> **Retomada automática:** se qualquer VM Spot sofrer preempção ou se você precisar pausar/reiniciar o job, basta reexecutar o mesmo comando com o mesmo `--run-name`. Todas as tasks já gravadas em `logs/*/completions/` são puladas automaticamente (`skip_completed=True`).

---

### Passo 5 — Monitorar o progresso (sem risco de queda de WebSocket)

Evite depender de `ray job logs -f` aberto por horas (o WebSocket do `kubectl exec` cai após ~15–30 min, sem afetar o job). Prefira checagens pontuais:

```bash
HEAD_POD=$(kubectl get pod -n datatrove -l ray.io/node-type=head -o jsonpath='{.items[0].metadata.name}')

# 1) Status do job (RUNNING / SUCCEEDED / FAILED) e JOB_ID
kubectl exec -n datatrove "$HEAD_POD" -- ray job list --address http://127.0.0.1:8265

# 2) Últimas 60 linhas de log (troque pelo JOB_ID)
kubectl exec -n datatrove "$HEAD_POD" -- ray job logs --address http://127.0.0.1:8265 raysubmit_XXXXXX | tail -n 60

# 3) Resumo das etapas já finalizadas
kubectl exec -n datatrove "$HEAD_POD" -- ray job logs --address http://127.0.0.1:8265 raysubmit_XXXXXX | grep -E "INICIANDO ETAPA|CONCLUÍDA ETAPA"

# 4) Ver autoscaling dos nós e pods no GKE
kubectl get pods -n datatrove
```

---

### Passo 6 — Validar os resultados finais no GCS

Quando o job mostrar `Job 'raysubmit_...' succeeded`, confira todos os artefatos publicados em `gs://ds-local/datasets_ptbr_20b_mix_v1/`:

```bash
# Lista arquivos e tamanhos (esperado: train.bin ~40 GB, anneal.bin ~4 GB, val.bin ~400 MB)
gcloud storage ls -lh gs://ds-local/datasets_ptbr_20b_mix_v1/

# Ler o DATASHEET.md completo
gcloud storage cat gs://ds-local/datasets_ptbr_20b_mix_v1/DATASHEET.md

# Ler os metadados SHA-256 e contagens exatas de tokens
gcloud storage cat gs://ds-local/datasets_ptbr_20b_mix_v1/train_meta.json
gcloud storage cat gs://ds-local/datasets_ptbr_20b_mix_v1/val_meta.json
gcloud storage cat gs://ds-local/datasets_ptbr_20b_mix_v1/anneal_meta.json

# Ler o bloco pronto para colar na Seção 3 do notebook de treino
gcloud storage cat gs://ds-local/datasets_ptbr_20b_mix_v1/treino_snippet.txt
```

Checklist esperado na pasta raiz `gs://ds-local/datasets_ptbr_20b_mix_v1/`:
- `train.bin` (~40,0 GB) + `train_meta.json`
- `val.bin` (~400 MB) + `val_meta.json`
- `anneal.bin` (~4,0 GB) + `anneal_meta.json`
- `tokenizer.json` + `tokenizer_config.json`
- `data_manifest.json`
- `DATASHEET.md`
- `treino_snippet.txt`
- `pipeline/relatorios/estatisticas.json`

---

### Passo 7 — Encerrar o cluster e limpar intermediários (obrigatório para zerar custos)

1. **Apague o cluster GKE** imediatamente após conferir o Passo 6:
   ```bash
   gcloud container clusters delete datatrove-ptbr-completo --zone=us-central1-a --quiet
   ```
2. **Confirme que não restaram VMs ou discos cobrando:**
   ```bash
   gcloud container clusters list
   gcloud compute instances list
   gcloud compute disks list
   ```
3. *(Opcional, recomendado após validar os `.bin`)* **Apague os arquivos intermediários** (`01_limpo`, `02_dedup`, `03_splits`, `04_tokenized`) para pagar apenas pelos ~45 GB finais (~US$ 0,90/mês):
   ```bash
   # Preserva pipeline/relatorios/estatisticas.json e apaga apenas os intermediários pesados
   gcloud storage rm -r \
     gs://ds-local/datasets_ptbr_20b_mix_v1/pipeline/01_limpo \
     gs://ds-local/datasets_ptbr_20b_mix_v1/pipeline/02_dedup \
     gs://ds-local/datasets_ptbr_20b_mix_v1/pipeline/03_splits \
     gs://ds-local/datasets_ptbr_20b_mix_v1/pipeline/04_tokenized
   ```

---

### Passo 8 — Conectar ao Notebook de Treino (`Transformer_PTBR_1B_A100_40GB.ipynb`)

1. Baixe os arquivos finais do GCS para a pasta `ROOT` do ambiente de treino (ex.: disco local da VM com GPU A100/H100 ou Drive):
   ```bash
   gcloud storage cp \
     "gs://ds-local/datasets_ptbr_20b_mix_v1/*.bin" \
     "gs://ds-local/datasets_ptbr_20b_mix_v1/*_meta.json" \
     "gs://ds-local/datasets_ptbr_20b_mix_v1/tokenizer.json" \
     "gs://ds-local/datasets_ptbr_20b_mix_v1/data_manifest.json" \
     "gs://ds-local/datasets_ptbr_20b_mix_v1/DATASHEET.md" \
     /caminho/do/treino/datasets_ptbr_20b_mix_v1/
   ```
2. Cole na **Seção 3** do notebook de treino o conteúdo exato de `treino_snippet.txt`.
3. Na **Seção 4**, comente a linha `print(next(documents("train"))[:500])` (os dados já vêm pré-tokenizados deste pipeline).
4. O notebook validará automaticamente `tokenizer_sha`, `sha256` e `tamanho == 2 * tokens` antes de iniciar o treinamento.
