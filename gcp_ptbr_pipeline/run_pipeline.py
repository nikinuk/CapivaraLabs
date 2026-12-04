"""Orquestrador completo do pipeline PT-BR (20B tokens) no GCP (GKE + KubeRay) com DataTrove.

Gera diretamente os arquivos finais ``train.bin``, ``val.bin`` e ``anneal.bin`` (``uint16``)
no bucket GCS a partir das fontes configuradas em ``config.py``.

Uso típico dentro do cluster KubeRay (ou via ``ray job submit``):
    python -m gcp_ptbr_pipeline.run_pipeline \\
        --stage all \\
        --mode completo \\
        --executor ray \\
        --bucket gs://capivara-labs-datatrove \\
        --raw-stj gs://capivara-labs-datatrove/raw \\
        --run-name datasets_ptbr_20b_mix_v1
"""

from __future__ import annotations

import argparse
import math
from typing import Callable

from loguru import logger

from datatrove.executor import LocalPipelineExecutor, RayPipelineExecutor
from datatrove.executor.base import PipelineExecutor
from datatrove.pipeline.dedup import (
    MinhashDedupBuckets,
    MinhashDedupCluster,
    MinhashDedupFilter,
    MinhashDedupSignature,
)
from datatrove.pipeline.dedup.minhash import MinhashConfig
from datatrove.pipeline.filters import (
    FineWebQualityFilter,
    GopherQualityFilter,
    GopherRepetitionFilter,
    LanguageFilter,
)
from datatrove.pipeline.formatters import FTFYFormatter
from datatrove.pipeline.readers import HuggingFaceDatasetReader, JsonlReader
from datatrove.pipeline.writers import JsonlWriter
from datatrove.utils.hashing import HashConfig

from gcp_ptbr_pipeline.config import (
    AVISOS,
    BENCHMARKS,
    CATEGORIA_PARA_FATIA,
    FATIAS,
    FONTES,
    META_CAMPOS,
    N_DESCONT,
    PESOS_ANNEAL,
    PT_STOP_WORDS,
    TERMINAIS,
    PipelineSettings,
    SourceConfig,
    compute_source_doc_limit,
)
from gcp_ptbr_pipeline.custom_steps import (
    BenchmarkDecontaminationFilter,
    BrazilianPIIFormatter,
    CharAndDomainFilter,
    DeterministicSplitFilter,
    GCSDocumentTokenizer,
    PTBRC4QualityFilter,
    TxtReader,
    WeightedBinMerger,
    build_benchmark_ngrams_index,
)
from gcp_ptbr_pipeline.report import GenerateReportStep
from gcp_ptbr_pipeline.train_tokenizer import TrainBPETokenizerStep


def make_executor(
    settings: PipelineSettings,
    pipeline: list,
    logging_dir: str,
    tasks: int,
    cpus_per_task: int = 1,
    mem_per_cpu_gb: float = 2.5,
    depends: PipelineExecutor | None = None,
    highmem: bool = False,
    time_limit_s: int | None = None,
) -> PipelineExecutor:
    """Instancia ``RayPipelineExecutor`` (GKE + KubeRay) ou ``LocalPipelineExecutor``."""
    if settings.executor_mode == "ray":
        # Nota: RayTaskManager do DataTrove monta PlacementGroup apenas com CPU/memory/GPU
        # (não inclui `resources` customizados no bundle). Portanto, direcionamos nós highmem
        # via `cpus_per_task` e `mem_per_cpu_gb`, evitando travamento do PlacementGroup.
        return RayPipelineExecutor(
            pipeline=pipeline,
            tasks=tasks,
            workers=settings.max_workers,
            cpus_per_task=cpus_per_task,
            mem_per_cpu_gb=mem_per_cpu_gb,
            logging_dir=logging_dir,
            depends=depends,
            randomize_start_duration=settings.randomize_start_duration if tasks > 1 else 0,
            time=time_limit_s,
        )

    workers = min(tasks, settings.max_workers) if settings.max_workers > 0 else min(tasks, 8)
    return LocalPipelineExecutor(
        pipeline=pipeline,
        tasks=tasks,
        workers=workers,
        logging_dir=logging_dir,
        depends=depends,
    )


def _run_checked(executor: PipelineExecutor, label: str) -> None:
    """Executa o ``PipelineExecutor`` e falha imediatamente se algum rank ficar incompleto."""
    executor.run()
    incomplete = executor.get_incomplete_ranks(skip_completed=True)
    if incomplete:
        raise RuntimeError(
            f"Etapa '{label}' terminou com {len(incomplete)}/{executor.world_size} ranks incompletos "
            f"(primeiros ranks: {incomplete[:10]}). Verifique os logs em {executor.logging_dir.path}."
        )


def _make_hf_adapter(text_key: str, fonte: str, categoria: str, licenca: str) -> Callable:
    """Cria adapter serializável para extrair texto e apenas ``META_CAMPOS`` relevantes."""
    meta_campos = tuple(META_CAMPOS)

    def adapter(self, data: dict, path: str, id_in_file: int | str) -> dict:
        meta = {k: data[k] for k in meta_campos if k in data and data[k] is not None}
        meta["fonte"] = fonte
        meta["categoria"] = categoria
        meta["licenca"] = licenca
        return {
            "text": data.get(text_key) or "",
            "id": str(data.get("id", f"{fonte}/{path}/{id_in_file}")),
            "metadata": meta,
        }

    return adapter


def _tasks_for_source(source: SourceConfig, mode: str) -> int:
    if mode == "completo":
        return source.tasks_completo
    if mode == "medio":
        return source.tasks_medio
    return source.tasks_demo


def _limit_per_task(source: SourceConfig, settings: PipelineSettings, tasks: int) -> tuple[int, int]:
    """Retorna ``(total_limit, limit_per_task)`` aplicando teto automático quando ativo."""
    total = compute_source_doc_limit(source, settings)
    if total <= 0:
        return -1, -1
    return total, max(1, math.ceil(total / tasks))


def _clean_output_uri(settings: PipelineSettings, source: SourceConfig) -> str:
    """Agrupa ``especialista_pt`` e ``local`` sob ``juridico/`` para deduplicação conjunta."""
    if source.categoria in ("especialista_pt", "local"):
        return f"{settings.pipe_uri}/01_limpo/juridico/{source.categoria}/{source.nome}"
    return settings.clean_uri(source.categoria, source.nome)


def run_stage_clean(settings: PipelineSettings, stj_format: str = "txt") -> None:
    """Etapa 1: Ingestão, normalização e filtragem de qualidade por fonte."""
    logger.info("=== ETAPA 1: Ingestão e Limpeza por Fonte ===")
    for source in FONTES:
        tasks = _tasks_for_source(source, settings.mode)
        total_limit, limit = _limit_per_task(source, settings, tasks)
        out_uri = _clean_output_uri(settings, source)

        if source.tipo == "hf":
            reader = HuggingFaceDatasetReader(
                dataset=source.repo,
                dataset_options={"name": source.config, "split": source.split},
                streaming=True,
                limit=limit,
                adapter=_make_hf_adapter(source.campo, source.nome, source.categoria, source.licenca),
            )
        else:
            raw_path = f"{settings.raw_stj_uri.rstrip('/')}/{source.subpath}"
            meta = {"fonte": source.nome, "categoria": source.categoria, "licenca": source.licenca}
            if stj_format == "jsonl":
                reader = JsonlReader(raw_path, limit=limit, default_metadata=meta)
            else:
                reader = TxtReader(raw_path, limit=limit, default_metadata=meta)

        is_web = source.categoria == "web_pt"
        is_legal = source.categoria in ("especialista_pt", "local")

        steps: list = [
            reader,
            FTFYFormatter(),
            CharAndDomainFilter(
                min_chars=settings.min_chars,
                max_chars=settings.max_chars,
                only_br_domains=settings.so_dominios_br and is_web,
                min_language_score=settings.min_language_score_web_alta if is_web else 0.0,
                min_int_score=settings.min_int_score_web_alta if is_web else 0.0,
            ),
            LanguageFilter(
                languages=[source.idioma],
                backend="glotlid",
                language_threshold=0.65,
            ),
            GopherRepetitionFilter(
                language="por",
                # Acórdãos e decisões jurídicas repetem cabeçalhos/ementas e citações de súmulas
                dup_n_grams=((5, 0.30), (6, 0.28), (7, 0.26), (8, 0.24), (9, 0.22), (10, 0.20))
                if is_legal
                else ((5, 0.15), (6, 0.14), (7, 0.13), (8, 0.12), (9, 0.11), (10, 0.10)),
            ),
        ]

        if is_web:
            steps.extend(
                [
                    GopherQualityFilter(language="por", stop_words=PT_STOP_WORDS),
                    PTBRC4QualityFilter(
                        language="por",
                        filter_no_terminal_punct=False,
                        avisos=AVISOS,
                        terminais=TERMINAIS,
                    ),
                    FineWebQualityFilter(language="por", stop_chars=TERMINAIS),
                ]
            )
            if settings.aplicar_pii_web:
                steps.append(BrazilianPIIFormatter())
        elif is_legal:
            # Parâmetros calibrados para ementas e acórdãos (números de processo/artigos reduzem % alfabética)
            steps.append(
                GopherQualityFilter(
                    language="por",
                    stop_words=PT_STOP_WORDS,
                    min_doc_words=30,
                    max_bullet_lines_ratio=None,
                    max_non_alpha_words_ratio=0.60,
                )
            )
            if settings.aplicar_pii_juridico:
                steps.append(BrazilianPIIFormatter())

        steps.append(JsonlWriter(out_uri, compression="gzip"))

        logger.info(
            f"Executando limpeza para '{source.nome}' ({source.categoria}) com "
            f"tasks={tasks}, total_limit={total_limit:,}, limit/task={limit:,}"
        )
        executor = make_executor(
            settings=settings,
            pipeline=steps,
            logging_dir=f"{settings.logs_uri}/01_limpo/{source.nome}",
            tasks=tasks,
            cpus_per_task=1,
            mem_per_cpu_gb=3.0,
        )
        _run_checked(executor, f"clean/{source.nome}")


def _run_minhash_group(
    settings: PipelineSettings,
    group_name: str,
    input_uri: str,
    output_uri: str,
    output_filename: str,
    tasks: int,
) -> None:
    """Executa os 4 estágios do MinHash LSH (PT-BR) com estágio 3 no nó high-memory."""
    mh_cfg = MinhashConfig(
        hash_config=HashConfig(hash_fc="sha1", precision=64),
        num_buckets=14,
        hashes_per_bucket=8,
        n_grams=5,
    )
    mh_tmp = f"{settings.pipe_uri}/02_dedup/_tmp_minhash/{group_name}"
    mh_logs = f"{settings.logs_uri}/02_dedup/{group_name}"
    input_reader = JsonlReader(input_uri)

    bucket_subtasks = 1 if settings.mode == "demo" else (4 if settings.mode == "medio" else 16)

    s1 = make_executor(
        settings=settings,
        pipeline=[
            input_reader,
            MinhashDedupSignature(output_folder=f"{mh_tmp}/signatures", config=mh_cfg, language="por"),
        ],
        logging_dir=f"{mh_logs}/s1_signatures",
        tasks=tasks,
        cpus_per_task=1,
        mem_per_cpu_gb=4.0,
    )
    s2 = make_executor(
        settings=settings,
        pipeline=[
            MinhashDedupBuckets(
                input_folder=f"{mh_tmp}/signatures",
                output_folder=f"{mh_tmp}/buckets",
                config=mh_cfg,
            ),
        ],
        logging_dir=f"{mh_logs}/s2_buckets",
        tasks=mh_cfg.num_buckets * bucket_subtasks,
        cpus_per_task=2,
        mem_per_cpu_gb=4.0,
        depends=s1,
    )
    s3 = make_executor(
        settings=settings,
        pipeline=[
            MinhashDedupCluster(
                input_folder=f"{mh_tmp}/buckets",
                output_folder=f"{mh_tmp}/remove_ids",
                config=mh_cfg,
            ),
        ],
        logging_dir=f"{mh_logs}/s3_cluster",
        tasks=1,
        cpus_per_task=8 if settings.mode == "completo" else 2,
        mem_per_cpu_gb=9.0 if settings.mode == "completo" else 4.0,
        depends=s2,
        highmem=True,
    )
    s4 = make_executor(
        settings=settings,
        pipeline=[
            input_reader,
            MinhashDedupFilter(input_folder=f"{mh_tmp}/remove_ids"),
            JsonlWriter(output_uri, output_filename=output_filename, compression="gzip"),
        ],
        logging_dir=f"{mh_logs}/s4_filter",
        tasks=tasks,
        cpus_per_task=1,
        mem_per_cpu_gb=4.0,
        depends=s3,
    )
    _run_checked(s4, f"dedup/{group_name}")


def run_stage_dedup(settings: PipelineSettings) -> None:
    """Etapa 2: Deduplicação MinHash LSH (obrigatória no bloco jurídico; opcional na web)."""
    logger.info("=== ETAPA 2: Deduplicação MinHash LSH ===")
    # Deduplica todas as fontes jurídicas juntas (LegalPT + RepoJus + Jurisprudências + STJ)
    # e separa novamente em 02_dedup/especialista_pt/ e 02_dedup/local/ via ${categoria}
    legal_tasks = max(4, settings.profile.dedup_tasks // 4)
    _run_minhash_group(
        settings=settings,
        group_name="juridico",
        input_uri=f"{settings.pipe_uri}/01_limpo/juridico",
        output_uri=f"{settings.pipe_uri}/02_dedup",
        output_filename="${categoria}/${rank}.jsonl.gz",
        tasks=legal_tasks,
    )

    if settings.dedup_web_pt:
        _run_minhash_group(
            settings=settings,
            group_name="web_pt",
            input_uri=f"{settings.pipe_uri}/01_limpo/web_pt",
            output_uri=settings.dedup_uri("web_pt"),
            output_filename="${rank}.jsonl.gz",
            tasks=settings.profile.dedup_tasks,
        )
    else:
        logger.info("dedup_web_pt=False: reaproveitando FineWeb-2 limpo (já deduplicado na origem).")


def _category_input_for_split(settings: PipelineSettings, categoria: str) -> str:
    if categoria in ("especialista_pt", "local"):
        return settings.dedup_uri(categoria)
    if categoria == "web_pt" and settings.dedup_web_pt:
        return settings.dedup_uri("web_pt")
    return f"{settings.pipe_uri}/01_limpo/{categoria}"


def run_stage_split(settings: PipelineSettings) -> None:
    """Etapa 3: Descontaminação (13-gramas ENEM/BLUEX/OAB) + split determinístico train/val."""
    logger.info("=== ETAPA 3: Descontaminação e Split Determinístico Train / Val ===")
    if settings.aplicar_descontaminacao:
        build_benchmark_ngrams_index(
            benchmarks=BENCHMARKS,
            output_folder=settings.reports_uri,
            n=N_DESCONT,
        )

    for categoria, fatia in CATEGORIA_PARA_FATIA.items():
        in_uri = _category_input_for_split(settings, categoria)
        tasks = settings.profile.tokenize_tasks_web if categoria == "web_pt" else settings.profile.tokenize_tasks_other

        pipeline: list = [JsonlReader(in_uri)]
        if settings.aplicar_descontaminacao:
            pipeline.append(BenchmarkDecontaminationFilter(index_folder=settings.reports_uri, n=N_DESCONT))
        pipeline.extend(
            [
                DeterministicSplitFilter(
                    keep_split="train",
                    val_fraction=settings.val_fraction,
                    seed=settings.seed,
                    exclusion_writer=JsonlWriter(settings.split_uri("val", fatia), compression="gzip"),
                ),
                JsonlWriter(settings.split_uri("train", fatia), compression="gzip"),
            ]
        )
        executor = make_executor(
            settings=settings,
            pipeline=pipeline,
            logging_dir=f"{settings.logs_uri}/03_splits/{fatia}",
            tasks=tasks,
            cpus_per_task=1,
            mem_per_cpu_gb=2.5,
        )
        _run_checked(executor, f"split/{fatia}")


def run_stage_tokenizer(settings: PipelineSettings) -> None:
    """Etapa 4: Treino do tokenizer BPE (vocab_size=32.000, <pad>/<unk>/<eos>) + fertilidade."""
    logger.info("=== ETAPA 4: Treino do Tokenizer BPE (32k) ===")
    slice_folders = {fatia: settings.split_uri("train", fatia) for fatia in FATIAS}
    slice_weights = {fatia: cfg.peso for fatia, cfg in FATIAS.items()}

    step = TrainBPETokenizerStep(
        slice_folders=slice_folders,
        slice_weights=slice_weights,
        output_folder=settings.root_uri,
        reports_folder=settings.reports_uri,
        vocab_size=settings.vocab_size,
        total_docs=settings.profile.tokenizer_docs,
        eos_token=settings.eos_token,
    )
    executor = make_executor(
        settings=settings,
        pipeline=[step],
        logging_dir=f"{settings.logs_uri}/04_tokenizer_train",
        tasks=1,
        cpus_per_task=8 if settings.mode == "completo" else 2,
        mem_per_cpu_gb=4.0,
        highmem=True,
    )
    _run_checked(executor, "tokenizer")


def run_stage_tokenize(settings: PipelineSettings) -> None:
    """Etapa 5: Tokenização distribuída (uint16 + EOS + shuffle interno) por split e fatia."""
    logger.info("=== ETAPA 5: Tokenização Distribuída (DocumentTokenizer) ===")
    for split in ("train", "val"):
        for fatia, slice_cfg in FATIAS.items():
            if split == "val":
                tasks = max(1, settings.profile.tokenize_tasks_other // 2)
            else:
                tasks = (
                    settings.profile.tokenize_tasks_web
                    if slice_cfg.categoria == "web_pt"
                    else settings.profile.tokenize_tasks_other
                )

            pipeline = [
                JsonlReader(settings.split_uri(split, fatia)),
                GCSDocumentTokenizer(
                    output_folder=settings.tokenized_uri(split, fatia),
                    tokenizer_uri=settings.tokenizer_gcs_path,
                    local_working_dir=f"{settings.local_scratch_dir}/tok_{split}_{fatia}",
                    save_filename=f"{split}_{fatia}",
                    eos_token=settings.eos_token,
                    shuffle_documents=True,
                    max_tokens_per_file=100_000_000,  # ~200 MB por shard .ds
                    seed=settings.seed,
                    upload_block_size=32 * 1024 * 1024,
                ),
            ]
            executor = make_executor(
                settings=settings,
                pipeline=pipeline,
                logging_dir=f"{settings.logs_uri}/05_tokenize/{split}/{fatia}",
                tasks=tasks,
                cpus_per_task=2 if settings.mode == "completo" else 1,
                mem_per_cpu_gb=3.0,
            )
            _run_checked(executor, f"tokenize/{split}/{fatia}")


def run_stage_merge(settings: PipelineSettings) -> None:
    """Etapa 6: Mistura ponderada e geração de train.bin, val.bin e anneal.bin (uint16)."""
    logger.info("=== ETAPA 6: Geração de train.bin, val.bin e anneal.bin ===")
    train_folders = {fatia: settings.tokenized_uri("train", fatia) for fatia in FATIAS}
    val_folders = {fatia: settings.tokenized_uri("val", fatia) for fatia in FATIAS}
    train_weights = {fatia: cfg.peso for fatia, cfg in FATIAS.items()}
    max_epochs = {fatia: cfg.max_epocas for fatia, cfg in FATIAS.items()}

    merges = [
        (
            "train.bin",
            train_folders,
            train_weights,
            max_epochs,
            settings.profile.train_tokens,
            settings.seed,
        ),
        (
            "val.bin",
            val_folders,
            train_weights,
            {k: 1 for k in FATIAS},  # Validação nunca repete épocas
            settings.profile.val_tokens,
            settings.seed + 1,
        ),
    ]
    if settings.gerar_anneal:
        merges.append(
            (
                "anneal.bin",
                train_folders,
                PESOS_ANNEAL,
                max_epochs,
                settings.profile.anneal_tokens,
                settings.seed + 2,
            )
        )

    for filename, folders, weights, ep_caps, target_tokens, seed in merges:
        step = WeightedBinMerger(
            slice_folders=folders,
            weights=weights,
            max_epochs=ep_caps,
            target_tokens=target_tokens,
            output_folder=settings.root_uri,
            output_filename=filename,
            local_working_dir=settings.local_scratch_dir,
            tokenizer_uri=settings.tokenizer_gcs_path,
            token_size=2,
            chunk_tokens=8192,
            seed=seed,
        )
        executor = make_executor(
            settings=settings,
            pipeline=[step],
            logging_dir=f"{settings.logs_uri}/06_merge/{filename.replace('.', '_')}",
            tasks=1,
            cpus_per_task=8 if settings.mode == "completo" else 2,
            mem_per_cpu_gb=8.0 if settings.mode == "completo" else 4.0,
            highmem=True,
        )
        _run_checked(executor, f"merge/{filename}")


def run_stage_report(settings: PipelineSettings, resolve_hf_revisions: bool = True) -> None:
    """Etapa 7: Gera DATASHEET.md (Seção 18), data_manifest.json (Seção 17) e estatisticas.json."""
    logger.info("=== ETAPA 7: Geração do DATASHEET.md, data_manifest.json e estatisticas.json ===")
    step = GenerateReportStep(settings=settings, resolve_hf_revisions=resolve_hf_revisions)
    executor = make_executor(
        settings=settings,
        pipeline=[step],
        logging_dir=f"{settings.logs_uri}/07_report",
        tasks=1,
        cpus_per_task=2,
        mem_per_cpu_gb=2.0,
    )
    executor.run()


def parse_args() -> argparse.Namespace:
    """Interpreta os argumentos da linha de comando."""
    parser = argparse.ArgumentParser(description="Pipeline DataTrove PT-BR 20B no GCP (GKE + KubeRay)")
    parser.add_argument(
        "--stage",
        choices=["all", "clean", "dedup", "split", "tokenizer", "tokenize", "merge", "report"],
        default="all",
        help="Etapa a executar (padrão: all).",
    )
    parser.add_argument("--mode", choices=["demo", "medio", "completo"], default="completo")
    parser.add_argument("--executor", choices=["ray", "local"], default="ray")
    parser.add_argument("--bucket", default="gs://capivara-labs-datatrove", help="URI base do bucket GCS ou pasta local")
    parser.add_argument("--raw-stj", default="gs://capivara-labs-datatrove/raw", help="URI contendo DS_STJ/DECISAO e ACORDAO")
    parser.add_argument("--run-name", default="datasets_ptbr_20b_mix_v1")
    parser.add_argument("--scratch-dir", default="/mnt/ssd/datatrove", help="SSD local no pod para shuffle e merge")
    parser.add_argument("--stj-format", choices=["txt", "jsonl"], default="txt")
    parser.add_argument("--only-br", action="store_true", help="Restringe web_pt apenas a domínios .br")
    parser.add_argument("--dedup-web", action="store_true", help="Executa MinHash também em web_pt")
    parser.add_argument("--no-decont", action="store_true", help="Desativa descontaminação 13-gramas (ENEM/BLUEX/OAB)")
    parser.add_argument(
        "--no-auto-cap",
        action="store_true",
        help="Desativa o teto automático em fineweb2_pt (lê todos os ~200M docs do por_Latn)",
    )
    parser.add_argument("--max-workers", type=int, default=-1)
    parser.add_argument("--ray-address", default="auto", help="Endereço do cluster Ray (ex.: auto)")
    return parser.parse_args()


def main() -> None:
    """Ponto de entrada principal do orquestrador."""
    args = parse_args()
    settings = PipelineSettings(
        bucket_uri=args.bucket,
        raw_stj_uri=args.raw_stj,
        run_name=args.run_name,
        mode=args.mode,
        executor_mode=args.executor,
        local_scratch_dir=args.scratch_dir,
        so_dominios_br=args.only_br,
        aplicar_descontaminacao=not args.no_decont,
        dedup_web_pt=args.dedup_web,
        use_auto_cap=not args.no_auto_cap,
        max_workers=args.max_workers,
    )

    if settings.executor_mode == "ray":
        import ray

        if not ray.is_initialized():
            ray.init(address=args.ray_address)
        logger.info(f"Conectado ao Ray cluster: {ray.cluster_resources()}")

    logger.info(
        f"Iniciando pipeline | stage={args.stage} | mode={settings.mode} "
        f"({settings.profile.train_tokens:,} train tokens) | root={settings.root_uri}"
    )

    stages = (
        ["clean", "dedup", "split", "tokenizer", "tokenize", "merge", "report"]
        if args.stage == "all"
        else [args.stage]
    )
    for st in stages:
        if st == "clean":
            run_stage_clean(settings, stj_format=args.stj_format)
        elif st == "dedup":
            run_stage_dedup(settings)
        elif st == "split":
            run_stage_split(settings)
        elif st == "tokenizer":
            run_stage_tokenizer(settings)
        elif st == "tokenize":
            run_stage_tokenize(settings)
        elif st == "merge":
            run_stage_merge(settings)
        elif st == "report":
            run_stage_report(settings)

    logger.success(f"Execução concluída! Saídas em {settings.root_uri}")


if __name__ == "__main__":
    main()
