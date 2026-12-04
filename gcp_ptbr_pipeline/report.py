"""Geração do DATASHEET.md (Seção 18), data_manifest.json (Seção 17) e estatisticas.json.

Agrega automaticamente os ``stats.json`` produzidos pelo DataTrove em todos os workers Ray,
os metadados ``*_meta.json`` (SHA-256) dos arquivos ``.bin``, a fertilidade do tokenizer e o
status da descontaminação de benchmarks (ENEM, BLUEX, OAB).
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from typing import Any

from loguru import logger

from datatrove.data import DocumentsPipeline
from datatrove.io import DataFolder, get_datafolder
from datatrove.pipeline.base import PipelineStep

from gcp_ptbr_pipeline.config import (
    BENCHMARKS,
    FATIAS,
    FONTES,
    N_DESCONT,
    PESOS_ANNEAL,
    PipelineSettings,
    SourceConfig,
)


def _stat_val(entry: Any) -> int:
    """Extrai o valor inteiro total de uma métrica do ``stats.json`` do DataTrove."""
    if isinstance(entry, dict):
        return int(entry.get("total", 0))
    if isinstance(entry, (int, float)):
        return int(entry)
    return 0


def _load_json_if_exists(folder: DataFolder, filename: str) -> Any | None:
    if not folder.isfile(filename):
        return None
    with folder.open(filename, "rt") as fh:
        return json.load(fh)


def _parse_datatrove_stats(stats_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Extrai lidos, aceitos, motivos de remoção e contagens de PII de um ``stats.json`` do DataTrove."""
    lidos = 0
    aceitos = 0
    motivos: Counter[str] = Counter()
    pii: Counter[str] = Counter()

    for block in stats_list:
        name = str(block.get("name", ""))
        stats = block.get("stats", {}) or {}

        if "READER" in name:
            lidos += _stat_val(stats.get("documents", 0))
        elif "WRITER" in name:
            aceitos += _stat_val(stats.get("total", 0))
        elif "FILTER" in name:
            # Coleta motivos específicos (dropped_<reason>)
            specific_sum = 0
            for k, v in stats.items():
                if k.startswith("dropped_"):
                    cnt = _stat_val(v)
                    if cnt > 0:
                        reason = k.removeprefix("dropped_")
                        motivos[reason] += cnt
                        specific_sum += cnt
            total_dropped = _stat_val(stats.get("dropped", 0))
            if total_dropped > specific_sum:
                # Filtro sem reason específico (ex.: LanguageFilter ou MinhashDedupFilter)
                fallback_key = _fallback_reason_name(name)
                motivos[fallback_key] += total_dropped - specific_sum
        elif "FORMATTER" in name or "PII" in name:
            for k, v in stats.items():
                if k.startswith("pii_"):
                    cnt = _stat_val(v)
                    if cnt > 0:
                        pii[k.removeprefix("pii_")] += cnt
        elif "DEDUP" in name:
            dropped = _stat_val(stats.get("dropped", 0))
            if dropped > 0:
                motivos["dedup_minhash"] += dropped

    return {
        "lidos": lidos,
        "aceitos": aceitos,
        "motivos": dict(motivos),
        "pii": dict(pii),
    }


def _fallback_reason_name(block_name: str) -> str:
    low = block_name.lower()
    if "language" in low:
        return "idioma"
    if "minhash" in low or "dedup" in low:
        return "dedup_minhash"
    if "gopher" in low:
        return "gopher"
    if "c4" in low:
        return "c4"
    if "fineweb" in low:
        return "fineweb"
    return block_name.strip().lower().replace(" ", "_")


def _resolve_hf_revision(source: SourceConfig) -> str:
    """Consulta o SHA de revisão atual do dataset no HF Hub (fallback '-' se offline)."""
    if source.tipo != "hf" or not source.repo:
        return "-"
    try:
        from huggingface_hub import HfApi

        info = HfApi().dataset_info(source.repo)
        return str(info.sha or "-")
    except Exception:
        return "-"


def generate_datasheet_and_manifest(
    settings: PipelineSettings,
    resolve_hf_revisions: bool = False,
) -> dict[str, Any]:
    """Gera ``data_manifest.json``, ``DATASHEET.md``, ``estatisticas.json`` e ``treino_snippet.txt``.

    Compatível com as verificações das seções 17, 18, 19 e 20 de
    ``Pipeline_Dataset_1B_Colab.ipynb`` e com ``Transformer_PTBR_1B_A100_40GB.ipynb``.

    Args:
        settings: Configurações globais da run.
        resolve_hf_revisions: Se True, consulta o SHA de commit de cada dataset HF online.

    Returns:
        Dicionário ``MANIFEST`` gravado em ``ROOT/data_manifest.json``.
    """
    root_df = get_datafolder(settings.root_uri)
    logs_df = get_datafolder(settings.logs_uri)
    reports_df = get_datafolder(settings.reports_uri)

    # 1) Metadados e misturas dos .bin (train, val, anneal)
    split_names = ["train", "val"] + (["anneal"] if settings.gerar_anneal else [])
    meta: dict[str, dict[str, Any]] = {}
    misturas: dict[str, dict[str, Any] | None] = {"train": {}, "val": {}, "anneal": None}

    for sp in split_names:
        sp_meta = _load_json_if_exists(root_df, f"{sp}_meta.json")
        if sp_meta:
            meta[sp] = sp_meta
        sp_manifest = _load_json_if_exists(root_df, f"{sp}.bin.manifest.json")
        if sp_manifest:
            misturas[sp] = {
                fatia: {
                    "tokens": info.get("tokens", info.get("written_tokens", 0)),
                    "unicos": info.get("unicos", info.get("available_unique_tokens", 0)),
                    "epocas": info.get("epocas", round(info.get("effective_epochs", 0.0), 2)),
                }
                for fatia, info in sp_manifest.get("slices", {}).items()
            }

    # 2) Estatísticas por fonte (Etapa 1: clean) + dedup (Etapa 2) + splits/descontaminação (Etapa 3)
    estados: dict[str, dict[str, Any]] = {}
    pii_total: Counter[str] = Counter()
    catalogo: list[dict[str, Any]] = []

    for src in FONTES:
        raw_stats = _load_json_if_exists(logs_df, f"01_limpo/{src.nome}/stats.json")
        if raw_stats is not None:
            parsed = _parse_datatrove_stats(raw_stats)
            estados[src.nome] = parsed
            pii_total.update(parsed["pii"])
            status = "ok"
        else:
            estados[src.nome] = {"lidos": 0, "aceitos": 0, "motivos": {}, "pii": {}}
            status = "nao_executado"

        catalogo.append(
            {
                "nome": src.nome,
                "tipo": src.tipo,
                "repo": src.repo,
                "config": src.config,
                "revisao": _resolve_hf_revision(src) if resolve_hf_revisions else "-",
                "licenca": src.licenca,
                "categoria": src.categoria,
                "status": status,
                "motivo": None,
            }
        )

    dedup_stats: dict[str, Any] = {}
    for group in ("juridico", "web_pt"):
        raw_dedup = _load_json_if_exists(logs_df, f"02_dedup/{group}/s4_filter/stats.json")
        if raw_dedup is not None:
            dedup_stats[group] = _parse_datatrove_stats(raw_dedup)

    split_stats: dict[str, Any] = {}
    decont_total_removed = 0
    for fatia in FATIAS:
        raw_split = _load_json_if_exists(logs_df, f"03_splits/{fatia}/stats.json")
        if raw_split is not None:
            parsed_sp = _parse_datatrove_stats(raw_split)
            split_stats[fatia] = parsed_sp
            decont_total_removed += parsed_sp["motivos"].get("contaminacao", 0)
            pii_total.update(parsed_sp["pii"])

    # 3) Tokenizer info & Benchmark decontamination status
    tok_info = _load_json_if_exists(reports_df, "tokenizer_info.json") or {
        "sha": (meta.get("train", {}).get("tokenizer_sha") or "-"),
        "vocab": settings.vocab_size,
        "fertilidade": {},
    }
    bench_status = _load_json_if_exists(reports_df, "benchmark_status.json") or {
        repo: ("desativado" if not settings.aplicar_descontaminacao else "não encontrado") for repo in BENCHMARKS
    }

    pesos = {f: cfg.peso for f, cfg in FATIAS.items()}
    criado_em = time.strftime("%Y-%m-%d %H:%M")
    train_tokens_actual = meta.get("train", {}).get("tokens", 0)
    val_tokens_actual = meta.get("val", {}).get("tokens", 0)

    # 4) Monta data_manifest.json (Seção 17 — 100% compatível com Transformer_PTBR_1B_A100_40GB.ipynb)
    manifest: dict[str, Any] = {
        "dataset": "pipeline_mix_1b",
        "subset": f"mix_v1_{settings.mode}",
        "only_br": settings.so_dominios_br,
        "train_tokens": train_tokens_actual,
        "val_tokens": val_tokens_actual,
        "tokenizer_docs": settings.profile.tokenizer_docs,
        "vocab": settings.vocab_size,
        "seed": settings.seed,
        "revision": "pipeline",
        "criado_em": criado_em,
        "modo": settings.mode,
        "fontes": catalogo,
        "filtros": {
            "limiar_idioma": 0.65,
            "minhash": "112 hashes = 14x8, shingles de 5 palavras",
            "web_auto_cap": settings.use_auto_cap,
            "descontaminacao": bench_status,
            "descontaminacao_removidos": decont_total_removed,
        },
        "mistura": {
            "train": misturas["train"],
            "val": misturas["val"],
            "anneal": misturas["anneal"] if settings.gerar_anneal else None,
            "pesos": pesos,
            "pesos_anneal": PESOS_ANNEAL,
        },
        "tokenizer": {
            "sha": tok_info["sha"],
            "vocab": tok_info["vocab"],
            "fertilidade": tok_info.get("fertilidade", {}),
        },
        "meta": meta,
    }

    with root_df.open("data_manifest.json", "wt") as mf:
        json.dump(manifest, mf, indent=2, ensure_ascii=False)

    # 5) Salva pipeline/relatorios/estatisticas.json
    estatisticas = {
        "estados": estados,
        "dedup": dedup_stats,
        "splits": split_stats,
        "pii_total": dict(pii_total),
        "descontaminacao_removidos": decont_total_removed,
    }
    with reports_df.open("estatisticas.json", "wt") as ef:
        json.dump(estatisticas, ef, indent=2, ensure_ascii=False)

    # 6) Monta DATASHEET.md (Seção 18 — mesma estrutura do Colab)
    linhas: list[str] = [
        f"# Datasheet · {settings.run_name}",
        "",
        f"Gerado em {criado_em} pelo pipeline DataTrove em GKE + KubeRay (modo `{settings.mode}`).",
        "",
        "## Fontes",
        "",
    ]
    for c in catalogo:
        origem = c.get("repo") or c["tipo"]
        cfg_str = c.get("config") or ""
        rev = (c.get("revisao") or "-")[:10]
        linhas.append(
            f"- **{c['nome']}** ({c['categoria']}) · {origem} {cfg_str} · "
            f"licença: {c['licenca']} · revisão `{rev}` · {c['status']}"
        )

    linhas += ["", "## O que cada etapa removeu", ""]
    for nome, est in estados.items():
        motivos_counter = Counter(est.get("motivos", {}))
        top = ", ".join(f"{m} {n:,}" for m, n in motivos_counter.most_common(6)) or "nenhum descarte registrado"
        linhas.append(f"- **{nome}** · lidos {est['lidos']:,}, aceitos {est['aceitos']:,} · {top}")

    if dedup_stats:
        linhas += ["", "### Deduplicação MinHash LSH (entre fontes)", ""]
        for group, dst in dedup_stats.items():
            rem_mh = dst["motivos"].get("dedup_minhash", 0)
            linhas.append(f"- **{group}** · lidos {dst['lidos']:,}, mantidos {dst['aceitos']:,}, duplicatas {rem_mh:,}")

    linhas += [
        "",
        "## Dados pessoais trocados por valores fictícios",
        "",
        f"{dict(pii_total)}",
        "",
        "Nomes de pessoas não foram tratados.",
        "",
        f"## Descontaminação ({N_DESCONT}-gramas)",
        "",
    ]
    for repo, st in bench_status.items():
        linhas.append(f"- {repo}: {st}")
    linhas.append(f"- Total de documentos removidos por contaminação: {decont_total_removed:,}")

    linhas += [
        "",
        "## Mistura de treino",
        "",
        f"Total: {train_tokens_actual:,} tokens; validação: {val_tokens_actual:,}.",
        "",
    ]
    if misturas["train"] and train_tokens_actual > 0:
        for fatia, info in sorted(misturas["train"].items(), key=lambda kv: -kv[1]["tokens"]):
            pct = info["tokens"] / train_tokens_actual
            linhas.append(f"- {fatia}: {pct:.1%} dos tokens ({info['tokens']:,}), {info['epocas']} épocas")

    if settings.gerar_anneal and misturas.get("anneal") and meta.get("anneal"):
        anneal_toks = meta["anneal"]["tokens"]
        linhas += ["", "## Mistura de annealing", "", f"Total: {anneal_toks:,} tokens.", ""]
        for fatia, info in sorted(misturas["anneal"].items(), key=lambda kv: -kv[1]["tokens"]):
            pct = info["tokens"] / max(1, anneal_toks)
            linhas.append(f"- {fatia}: {pct:.1%} dos tokens ({info['tokens']:,}), {info['epocas']} épocas")

    tok_sha_short = str(tok_info["sha"])[:16]
    linhas += [
        "",
        "## Tokenizer",
        "",
        f"BPE ByteLevel, {tok_info['vocab']:,} tokens, sha `{tok_sha_short}`. "
        f"Tokens por palavra: {tok_info.get('fertilidade', {})}.",
        "",
        "## Limites conhecidos",
        "",
        "- A identificação de idioma (GlotLID) não separa português brasileiro de europeu.",
        "- Os filtros heurísticos (Gopher/C4/FineWeb) removem parte do texto informal e de listas.",
        "- Nomes próprios de pessoas não são mascarados pelo filtro de PII.",
    ]

    datasheet_md = "\n".join(linhas) + "\n"
    with root_df.open("DATASHEET.md", "wt") as ds_fh:
        ds_fh.write(datasheet_md)

    # 7) Snippet pronto para a seção 3 do notebook de treino (Seção 20)
    passos = math.ceil(train_tokens_actual / 16_384) if train_tokens_actual else 0
    snippet = (
        f'# ---- cole na seção 3 do notebook de treino ----\n'
        f'RUN_NAME = "{settings.run_name}"\n'
        f'DATASET = "{manifest["dataset"]}"\n'
        f'SUBSET = "{manifest["subset"]}"\n'
        f'ONLY_BR_DOMAINS = {manifest["only_br"]}\n'
        f'TRAIN_DATA_TOKENS = {manifest["train_tokens"]}\n'
        f'VAL_DATA_TOKENS = {manifest["val_tokens"]}\n'
        f'TOKENIZER_DOCS = {manifest["tokenizer_docs"]}\n'
        f'VOCAB_SIZE = {settings.vocab_size}\n'
        f'MAX_STEPS = {passos}   # uma passada pelo train.bin\n'
        f'# --------------------------------------------------\n'
    )
    with root_df.open("treino_snippet.txt", "wt") as sn_fh:
        sn_fh.write(snippet)

    logger.success(
        f"Relatórios gerados em {settings.root_uri}: DATASHEET.md, data_manifest.json, "
        f"treino_snippet.txt e pipeline/relatorios/estatisticas.json."
    )
    logger.info(f"\n{snippet}")
    return manifest


class GenerateReportStep(PipelineStep):
    """PipelineStep DataTrove (``tasks=1``) que gera DATASHEET.md, data_manifest.json e estatisticas.json."""

    type = "📋 - REPORT"
    name = "📋 Datasheet & Manifest"

    def __init__(self, settings: PipelineSettings, resolve_hf_revisions: bool = False) -> None:
        super().__init__()
        self.settings = settings
        self.resolve_hf_revisions = resolve_hf_revisions

    def run(self, data: DocumentsPipeline = None, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        """Executa a consolidação dos relatórios finais."""
        assert world_size == 1, "GenerateReportStep deve rodar com tasks=1."
        generate_datasheet_and_manifest(self.settings, resolve_hf_revisions=self.resolve_hf_revisions)
        self.stat_update("reports_generated", value=1)
