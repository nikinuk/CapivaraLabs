"""Treinamento do tokenizer BPE (vocab_size=32.000, <pad>/<unk>/<eos>) e cálculo de fertilidade."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Iterator

from loguru import logger

from datatrove.data import DocumentsPipeline
from datatrove.io import DataFolderLike, get_datafolder
from datatrove.pipeline.base import PipelineStep


def _read_slice_texts(folder_uri: DataFolderLike, limit: int) -> Iterator[str]:
    """Lê até ``limit`` textos de arquivos ``.jsonl*`` em uma pasta local ou GCS."""
    folder = get_datafolder(folder_uri)
    files = folder.list_files(glob_pattern="*.jsonl*")
    if not files:
        logger.warning(f"Pasta sem arquivos .jsonl* em {folder.path}; ignorada.")
        return

    collected = 0
    for rel_file in files:
        if collected >= limit:
            break
        is_gz = rel_file.endswith(".gz")
        with folder.open(rel_file, mode="rb") as raw_fh:
            stream = gzip.open(raw_fh, mode="rt", encoding="utf-8", errors="replace") if is_gz else raw_fh
            for raw_line in stream:
                if collected >= limit:
                    break
                line = raw_line if isinstance(raw_line, str) else raw_line.decode("utf-8", errors="replace")
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = record.get("text", "")
                if text:
                    collected += 1
                    yield text


def _iter_sample_texts(
    slice_folders: dict[str, DataFolderLike],
    slice_weights: dict[str, float],
    total_docs: int,
) -> Iterator[str]:
    """Itera textos amostrados proporcionalmente aos pesos das fatias."""
    active = {k: float(w) for k, w in slice_weights.items() if w > 0 and k in slice_folders}
    w_sum = sum(active.values())
    if w_sum <= 0:
        raise ValueError("Nenhuma fatia válida fornecida para treino do tokenizer.")

    quotas = {k: max(1, int(total_docs * (w / w_sum))) for k, w in active.items()}
    logger.info(f"Amostragem para treino do tokenizer ({total_docs:,} docs alvo): {quotas}")

    for slice_name, quota in quotas.items():
        collected = 0
        for text in _read_slice_texts(slice_folders[slice_name], limit=quota):
            collected += 1
            yield text
        logger.info(f"Fatia '{slice_name}': coletados {collected:,}/{quota:,} documentos para o tokenizer.")


def train_bpe_tokenizer(
    slice_folders: dict[str, DataFolderLike],
    slice_weights: dict[str, float],
    output_folder: DataFolderLike,
    reports_folder: DataFolderLike | None = None,
    vocab_size: int = 32_000,
    total_docs: int = 300_000,
    eos_token: str = "<eos>",
    min_frequency: int = 2,
    fertility_docs_per_slice: int = 200,
) -> str:
    """Treina um tokenizer ByteLevel BPE idêntico à seção 14 do Colab e calcula fertilidade.

    Salva ``tokenizer.json`` e ``tokenizer_config.json`` diretamente em ``output_folder`` (``ROOT``),
    e grava ``tokenizer_info.json`` (``sha``, ``vocab``, ``eos_token_id``, ``fertilidade``) em
    ``reports_folder`` para alimentar o ``data_manifest.json`` e o ``DATASHEET.md``.

    Args:
        slice_folders: Mapeamento ``{fatia: uri_jsonl_train}``.
        slice_weights: Pesos de amostragem por fatia.
        output_folder: Pasta raiz da run (ex.: ``gs://bucket/run_name``).
        reports_folder: Pasta de relatórios (padrão: ``output_folder``).
        vocab_size: Tamanho do vocabulário (padrão 32.000 — cabe em ``uint16``).
        total_docs: Total aproximado de documentos lidos para treinar o BPE.
        eos_token: Token especial de fim de documento (padrão ``"<eos>"``).
        min_frequency: Frequência mínima para merges BPE.
        fertility_docs_per_slice: Documentos por fatia usados no cálculo de fertilidade (tokens/palavra).

    Returns:
        Caminho/URI do ``tokenizer.json`` salvo.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    special_tokens = ["<pad>", "<unk>", eos_token]

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    logger.info(f"Iniciando treino do tokenizer ByteLevel BPE (vocab_size={vocab_size:,})...")
    tokenizer.train_from_iterator(
        _iter_sample_texts(slice_folders, slice_weights, total_docs),
        trainer=trainer,
        length=total_docs,
    )

    actual_vocab = tokenizer.get_vocab_size()
    assert actual_vocab <= 65535, f"Vocabulário {actual_vocab} não cabe em uint16 (<= 65535)."
    eos_id = tokenizer.token_to_id(eos_token)

    # Round-trip check idêntico ao notebook Colab
    sample_pt = "A inteligência artificial pode aprender português brasileiro."
    assert tokenizer.decode(tokenizer.encode(sample_pt).ids) == sample_pt, "Falha no round-trip do tokenizer."

    out_df = get_datafolder(output_folder)
    with tempfile.TemporaryDirectory(prefix="dt_tok_train_") as tmp_dir:
        local_json = Path(tmp_dir) / "tokenizer.json"
        tokenizer.save(str(local_json))
        tokenizer_sha = hashlib.sha256(local_json.read_bytes()).hexdigest()

        with open(local_json, "rb") as src, out_df.open("tokenizer.json", "wb") as dst:
            shutil.copyfileobj(src, dst)

    # Calcula fertilidade (tokens por palavra) por fatia, igual à seção 14
    fertilidade: dict[str, float] = {}
    for slice_name, folder_uri in slice_folders.items():
        texts = list(_read_slice_texts(folder_uri, limit=fertility_docs_per_slice))
        if not texts:
            continue
        words = sum(len(t.split()) for t in texts)
        toks = sum(len(enc.ids) for enc in tokenizer.encode_batch(texts))
        fertilidade[slice_name] = round(toks / max(1, words), 2)

    tok_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": eos_token,
        "eos_token": eos_token,
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "vocab_size": actual_vocab,
        "eos_token_id": eos_id,
        "model_max_length": 4096,
    }
    with out_df.open("tokenizer_config.json", "wt") as cfg_fh:
        json.dump(tok_config, cfg_fh, indent=2, ensure_ascii=False)

    tok_info = {
        "sha": tokenizer_sha,
        "vocab": actual_vocab,
        "eos_token": eos_token,
        "eos_token_id": eos_id,
        "fertilidade": fertilidade,
    }
    rep_df = get_datafolder(reports_folder or output_folder)
    with rep_df.open("tokenizer_info.json", "wt") as info_fh:
        json.dump(tok_info, info_fh, indent=2, ensure_ascii=False)

    saved_path = out_df.resolve_paths("tokenizer.json")
    logger.success(
        f"Tokenizer salvo em {saved_path} "
        f"(vocab={actual_vocab:,}, eos_id={eos_id}, sha={tokenizer_sha[:16]}, fertilidade={fertilidade})."
    )
    return saved_path


class TrainBPETokenizerStep(PipelineStep):
    """PipelineStep DataTrove (``tasks=1``) que treina o tokenizer BPE no nó highmem do Ray.

    Args:
        slice_folders: Mapeamento ``{fatia: uri_jsonl_train}``.
        slice_weights: Pesos de amostragem por fatia.
        output_folder: Pasta raiz da run (onde será gravado ``tokenizer.json``).
        reports_folder: Pasta de relatórios para ``tokenizer_info.json``.
        vocab_size: Tamanho do vocabulário (padrão 32.000).
        total_docs: Número de documentos para treino do tokenizer.
        eos_token: Token especial de fim de documento (padrão ``"<eos>"``).
    """

    type = "🔤 - TOKENIZER TRAIN"
    name = "🔤 Train BPE Tokenizer"
    _requires_dependencies = ["tokenizers"]

    def __init__(
        self,
        slice_folders: dict[str, DataFolderLike],
        slice_weights: dict[str, float],
        output_folder: DataFolderLike,
        reports_folder: DataFolderLike | None = None,
        vocab_size: int = 32_000,
        total_docs: int = 300_000,
        eos_token: str = "<eos>",
    ) -> None:
        super().__init__()
        self.slice_folders = slice_folders
        self.slice_weights = slice_weights
        self.output_folder = output_folder
        self.reports_folder = reports_folder
        self.vocab_size = vocab_size
        self.total_docs = total_docs
        self.eos_token = eos_token

    def run(self, data: DocumentsPipeline = None, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        """Executa o treino do tokenizer em um único worker."""
        assert world_size == 1, "TrainBPETokenizerStep deve rodar com tasks=1."
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
        train_bpe_tokenizer(
            slice_folders=self.slice_folders,
            slice_weights=self.slice_weights,
            output_folder=self.output_folder,
            reports_folder=self.reports_folder,
            vocab_size=self.vocab_size,
            total_docs=self.total_docs,
            eos_token=self.eos_token,
        )
        self.stat_update("tokenizer_trained", value=1)
