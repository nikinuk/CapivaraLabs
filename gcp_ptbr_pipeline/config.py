"""Configurações centrais do pipeline PT-BR (20B tokens) no GCP com DataTrove."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field


# Stop words e regras linguísticas em português (sincronizadas com fineweb-2.ipynb)
# O GopherQualityFilter do DataTrove usa stop words em inglês por padrão; passe PT_STOP_WORDS explicitamente!
STOP_WORDS: dict[str, set[str]] = {
    "por": set(
        """de a o que e do da em um para é com não uma os no se na por mais as dos como mas foi ao ele das
        tem à seu sua ou ser quando muito há nos já está eu também só pelo pela até isso ela entre era depois sem
        mesmo aos ter seus quem nas me esse eles estão você tinha foram essa num nem suas meu às minha têm numa
        pelos elas havia seja qual será nós tenho lhe deles essas esses pelas este fosse dele tu te vocês vos
        lhes meus minhas teu tua nosso nossa nossos nossas dela delas esta estes estas aquele aquela aqueles
        aquelas isto aquilo são""".split()
    ),
    "eng": {"the", "be", "to", "of", "and", "that", "have", "with"},
}
PT_STOP_WORDS: list[str] = sorted(STOP_WORDS["por"])

PONTUACAO: str = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~«»“”‘’…–—"
TERMINAIS: tuple[str, ...] = (".", "!", "?", '"', "”", "'", "’", "…", ":", ";")
AVISOS: tuple[str, ...] = (
    "javascript",
    "uso de cookies",
    "usamos cookies",
    "utiliza cookies",
    "aceitar cookies",
    "política de cookies",
    "política de privacidade",
    "politica de privacidade",
    "termos de uso",
    "cookie policy",
    "uses cookies",
    "privacy policy",
    "terms of use",
)

BENCHMARKS: tuple[str, ...] = (
    "eduagarcia/enem_challenge",
    "portuguese-benchmark-datasets/BLUEX",
    "eduagarcia/oab_exams",
)
N_DESCONT: int = 13

META_CAMPOS: frozenset[str] = frozenset(
    [
        "url",
        "title",
        "id",
        "int_score",
        "score",
        "language_score",
        "license",
        "repo_name",
        "path",
        "dump",
    ]
)


@dataclass(frozen=True)
class SourceConfig:
    """Definição de uma fonte de dados (Hugging Face Hub ou arquivos .txt no GCS/local)."""

    nome: str
    tipo: str  # "hf" | "txt"
    categoria: str  # "web_pt" | "ref_pt" | "especialista_pt" | "local"
    idioma: str = "por_Latn"
    licenca: str = "unspecified"
    fator_coleta: float = 1.0
    # Campos para tipo == "hf"
    repo: str | None = None
    config: str | None = None
    split: str = "train"
    campo: str = "text"
    # Campos para tipo == "txt"
    subpath: str | None = None
    # Paralelismo recomendado na etapa de ingestão/limpeza no modo completo
    tasks_completo: int = 32
    tasks_medio: int = 8
    tasks_demo: int = 2
    min_docs: int = 0
    # Limite opcional global no modo demo/medio (-1 = tudo)
    demo_limit_total: int = 10_000
    medio_limit_total: int = -1
    # Teto automático baseado em TRAIN_TOKENS * peso * fator_coleta (evita ler 200M docs do FineWeb-2 à toa)
    auto_cap: bool = False
    est_tokens_per_doc: int = 600


@dataclass(frozen=True)
class SliceConfig:
    """Definição de uma fatia na mistura final."""

    nome: str
    categoria: str
    nivel: str | None  # "alta" | None
    peso: float
    max_epocas: int = 4


@dataclass(frozen=True)
class ProfileConfig:
    """Orçamento de tokens e parâmetros de escala por modo."""

    nome: str
    train_tokens: int
    val_tokens: int
    anneal_tokens: int
    tokenizer_docs: int
    dedup_tasks: int
    tokenize_tasks_web: int
    tokenize_tasks_other: int


PERFIS: dict[str, ProfileConfig] = {
    "demo": ProfileConfig(
        nome="demo",
        train_tokens=20_000_000,
        val_tokens=200_000,
        anneal_tokens=2_000_000,
        tokenizer_docs=20_000,
        dedup_tasks=4,
        tokenize_tasks_web=4,
        tokenize_tasks_other=2,
    ),
    "medio": ProfileConfig(
        nome="medio",
        train_tokens=500_000_000,
        val_tokens=5_000_000,
        anneal_tokens=50_000_000,
        tokenizer_docs=100_000,
        dedup_tasks=32,
        tokenize_tasks_web=32,
        tokenize_tasks_other=8,
    ),
    "completo": ProfileConfig(
        nome="completo",
        train_tokens=20_000_000_000,
        val_tokens=200_000_000,
        anneal_tokens=2_000_000_000,
        tokenizer_docs=300_000,
        dedup_tasks=256,
        tokenize_tasks_web=256,
        tokenize_tasks_other=32,
    ),
}


FONTES: list[SourceConfig] = [
    SourceConfig(
        nome="wikipedia_pt",
        tipo="hf",
        repo="wikimedia/wikipedia",
        config="20231101.pt",
        campo="text",
        categoria="ref_pt",
        idioma="por_Latn",
        licenca="CC BY-SA 4.0 e GFDL",
        fator_coleta=1.3,
        min_docs=5_000,
        tasks_completo=32,
        demo_limit_total=5_000,
    ),
    SourceConfig(
        nome="fineweb2_pt",
        tipo="hf",
        repo="HuggingFaceFW/fineweb-2",
        config="por_Latn",
        campo="text",
        categoria="web_pt",
        idioma="por_Latn",
        licenca="ODC-BY 1.0 + termos do Common Crawl",
        fator_coleta=2.2,
        tasks_completo=512,
        tasks_medio=32,
        tasks_demo=4,
        demo_limit_total=20_000,
        medio_limit_total=-1,
        auto_cap=True,
        est_tokens_per_doc=600,
    ),
    SourceConfig(
        nome="LegalPT_dedup",
        tipo="hf",
        repo="eduagarcia/LegalPT_dedup",
        config="all",
        campo="text",
        categoria="especialista_pt",
        idioma="por_Latn",
        licenca="defina_licenca",
        fator_coleta=1.3,
        tasks_completo=32,
        demo_limit_total=5_000,
    ),
    SourceConfig(
        nome="RepoJus",
        tipo="hf",
        repo="andrebadini/repojus",
        config="default",
        campo="texto_integral",
        categoria="especialista_pt",
        idioma="por_Latn",
        licenca="CC BY 4.0",
        fator_coleta=1.3,
        tasks_completo=32,
        demo_limit_total=5_000,
    ),
    SourceConfig(
        nome="Jurisprudencias_Br",
        tipo="hf",
        repo="celsowm/jurisprudencias_br",
        config="default",
        campo="ementa",
        categoria="especialista_pt",
        idioma="por_Latn",
        licenca="defina_licenca",
        fator_coleta=1.3,
        tasks_completo=16,
        demo_limit_total=5_000,
    ),
    SourceConfig(
        nome="STJ_Decisoes",
        tipo="txt",
        subpath="DS_STJ/DECISAO",
        categoria="local",
        idioma="por_Latn",
        licenca="defina_licenca",
        fator_coleta=1.0,
        tasks_completo=32,
        demo_limit_total=5_000,
    ),
    SourceConfig(
        nome="STJ_Acordaos",
        tipo="txt",
        subpath="DS_STJ/ACORDAO",
        categoria="local",
        idioma="por_Latn",
        licenca="defina_licenca",
        fator_coleta=1.0,
        tasks_completo=32,
        demo_limit_total=5_000,
    ),
]


FATIAS: dict[str, SliceConfig] = {
    "web_pt_alta": SliceConfig(nome="web_pt_alta", categoria="web_pt", nivel="alta", peso=0.55, max_epocas=4),
    "ref_pt": SliceConfig(nome="ref_pt", categoria="ref_pt", nivel=None, peso=0.10, max_epocas=4),
    "especialista_pt": SliceConfig(
        nome="especialista_pt", categoria="especialista_pt", nivel="alta", peso=0.30, max_epocas=4
    ),
    "local": SliceConfig(nome="local", categoria="local", nivel=None, peso=0.05, max_epocas=4),
}

PESOS_ANNEAL: dict[str, float] = {
    "web_pt_alta": 0.10,
    "especialista_pt": 0.80,
    "local": 0.10,
}

# Mapeamento categoria -> nome da fatia final
CATEGORIA_PARA_FATIA: dict[str, str] = {s.categoria: s.nome for s in FATIAS.values()}


@dataclass
class PipelineSettings:
    """Parâmetros de execução e layout de diretórios (GCS ou local)."""

    bucket_uri: str = field(default_factory=lambda: os.environ.get("DATATROVE_BUCKET", "gs://capivara-labs-datatrove"))
    raw_stj_uri: str = field(
        default_factory=lambda: os.environ.get("DATATROVE_RAW_STJ", "gs://capivara-labs-datatrove/raw")
    )
    run_name: str = field(default_factory=lambda: os.environ.get("RUN_NAME", "datasets_ptbr_20b_mix_v1"))
    mode: str = "completo"  # "demo" | "medio" | "completo"
    executor_mode: str = "ray"  # "ray" | "local"
    local_scratch_dir: str = field(default_factory=lambda: os.environ.get("LOCAL_SCRATCH_DIR", "/mnt/ssd/datatrove"))

    # Hiperparâmetros de limpeza e tokenização (alinhados ao Transformer_PTBR_1B_A100_40GB.ipynb)
    vocab_size: int = 32_000
    eos_token: str = "<eos>"
    min_chars: int = 200
    max_chars: int = 100_000
    so_dominios_br: bool = False
    aplicar_pii_web: bool = True
    aplicar_pii_juridico: bool = False
    aplicar_descontaminacao: bool = True
    dedup_web_pt: bool = False  # FineWeb-2 já vem deduplicado; ative True se incluir WARC/múltiplas fontes web
    use_auto_cap: bool = True  # Limita fontes gigantes (fineweb2_pt) por TRAIN_TOKENS * peso * fator_coleta
    gerar_anneal: bool = True
    val_fraction: float = 0.01  # ~1% para split de validação determinístico
    seed: int = 42

    # Limiar de qualidade para fatias com nivel="alta" (aplicado quando o metadado existe)
    min_language_score_web_alta: float = 0.80
    min_int_score_web_alta: float = 0.0  # ajuste para 3.0 se usar dataset com anotação educacional int_score

    # Concorrência do Ray / Local
    max_workers: int = -1  # -1 usa todos os slots disponíveis do cluster
    randomize_start_duration: int = 60

    @property
    def profile(self) -> ProfileConfig:
        """Retorna o perfil correspondente ao modo configurado."""
        return PERFIS[self.mode]

    @property
    def root_uri(self) -> str:
        """Pasta raiz da run (onde ficam train.bin, val.bin, anneal.bin e tokenizer)."""
        return f"{self.bucket_uri.rstrip('/')}/{self.run_name}"

    @property
    def pipe_uri(self) -> str:
        """Pasta base para artefatos intermediários do pipeline."""
        return f"{self.root_uri}/pipeline"

    @property
    def logs_uri(self) -> str:
        """Pasta base de logs e completions do DataTrove (deve ser compartilhada no GCS)."""
        return f"{self.root_uri}/logs"

    @property
    def tokenizer_gcs_path(self) -> str:
        """Caminho do arquivo tokenizer.json diretamente em ROOT (compatível com o notebook de treino)."""
        return f"{self.root_uri}/tokenizer.json"

    @property
    def reports_uri(self) -> str:
        """Pasta de relatórios intermediários (estatisticas.json, tokenizer_info.json, benchmarks)."""
        return f"{self.pipe_uri}/relatorios"

    def clean_uri(self, categoria: str, fonte: str) -> str:
        """Caminho da etapa 01_limpo para uma fonte."""
        return f"{self.pipe_uri}/01_limpo/{categoria}/{fonte}"

    def dedup_uri(self, categoria: str) -> str:
        """Caminho da etapa 02_dedup para uma categoria."""
        return f"{self.pipe_uri}/02_dedup/{categoria}"

    def split_uri(self, split: str, fatia: str) -> str:
        """Caminho da etapa 03_splits (train ou val) para uma fatia."""
        return f"{self.pipe_uri}/03_splits/{split}/{fatia}"

    def tokenized_uri(self, split: str, fatia: str) -> str:
        """Caminho dos shards .ds tokenizados por split e fatia."""
        return f"{self.pipe_uri}/04_tokenized/{split}/{fatia}"


def compute_source_doc_limit(source: SourceConfig, settings: PipelineSettings) -> int:
    """Calcula o limite global de documentos a ler de uma fonte no modo configurado.

    Para fontes com ``auto_cap=True`` (como ``fineweb2_pt``, que tem ~200M docs / ~145B tokens),
    calcula o teto automaticamente via::

        target_clean_tokens = (train_tokens + val_tokens) * peso_fatia + anneal_tokens * peso_anneal
        doc_limit = ceil((target_clean_tokens * fator_coleta) / est_tokens_per_doc)

    Fontes curadas/jurídicas menores (``auto_cap=False``) retornam ``-1`` (leitura integral)
    nos modos ``medio`` e ``completo``.

    Args:
        source: Configuração da fonte.
        settings: Parâmetros globais da execução.

    Returns:
        Número máximo total de documentos a coletar, ou ``-1`` para sem limite.
    """
    if settings.use_auto_cap and source.auto_cap:
        slice_name = CATEGORIA_PARA_FATIA[source.categoria]
        slice_cfg = FATIAS[slice_name]
        profile = settings.profile

        target_clean_tokens = (profile.train_tokens + profile.val_tokens) * slice_cfg.peso
        if settings.gerar_anneal:
            target_clean_tokens += profile.anneal_tokens * PESOS_ANNEAL.get(slice_name, 0.0)

        raw_tokens_budget = round(target_clean_tokens * source.fator_coleta)
        auto_limit = max(source.min_docs, math.ceil(raw_tokens_budget / source.est_tokens_per_doc))
        if settings.mode == "demo" and source.demo_limit_total > 0:
            return min(auto_limit, source.demo_limit_total)
        return auto_limit

    if settings.mode == "demo":
        return source.demo_limit_total
    if settings.mode == "medio":
        return source.medio_limit_total
    return -1
