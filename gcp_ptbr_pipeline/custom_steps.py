"""Blocos customizados DataTrove para ingestão de .txt, filtros PT-BR, GCS e geração dos .bin."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
from loguru import logger
from numpy.random import default_rng

from datatrove.data import Document, DocumentsPipeline
from datatrove.io import DataFileLike, DataFolderLike, get_datafolder
from datatrove.pipeline.base import PipelineStep
from datatrove.pipeline.filters.base_filter import BaseFilter
from datatrove.pipeline.formatters.base import BaseFormatter
from datatrove.pipeline.readers.base import BaseDiskReader
from datatrove.pipeline.tokens.tokenizer import DocumentTokenizer
from datatrove.pipeline.writers.disk_base import DiskWriter
from datatrove.utils.text import split_into_sentences

from gcp_ptbr_pipeline.config import AVISOS, N_DESCONT, TERMINAIS


_CITATION_REGEX = re.compile(r"\[\d*]|\[edit]|\[citation needed]|\[editar]|\[carece de fontes]")
_RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_RE_IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_RE_CPF = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")
_RE_CPF11 = re.compile(r"\b\d{11}\b")
_RE_CNPJ = re.compile(r"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b")
_RE_TEL = re.compile(r"(?:\+55\s?)?(?:\(\d{2}\)|\b\d{2})[\s-]?9?\d{4}-\d{4}\b")
_RE_WORD = re.compile(r"\w+")


class TxtReader(BaseDiskReader):
    """Leitor de arquivos .txt (um arquivo = um Document) compatível com GCS e disco local.

    Trata automaticamente UTF-8 com BOM e faz fallback para cp1252/latin-1, comum em
    acórdãos e decisões judiciais brasileiras (ex.: DS_STJ).

    Args:
        data_folder: Diretório local ou URI remota (ex.: ``gs://bucket/raw/DS_STJ/DECISAO``).
        paths_file: Arquivo opcional listando os caminhos relativos a ler.
        limit: Limite máximo de documentos por task (-1 para sem limite).
        skip: Número de documentos iniciais a ignorar por task.
        file_progress: Exibir barra de progresso por arquivo.
        doc_progress: Exibir barra de progresso por documento.
        adapter: Função customizada de adaptação para ``Document``.
        text_key: Chave de texto no dicionário intermediário.
        id_key: Chave de ID no dicionário intermediário.
        default_metadata: Metadados padrão adicionados a todos os documentos.
        recursive: Buscar arquivos ``.txt`` recursivamente.
        glob_pattern: Padrão glob (padrão: ``*.txt``).
        shuffle_files: Embaralhar ordem dos arquivos dentro do shard.
        add_file_path: Incluir caminho completo do arquivo em ``metadata["file_path"]``.
        fallback_encoding: Codificação de fallback caso UTF-8 falhe.
    """

    name = "📄 Txt"

    def __init__(
        self,
        data_folder: DataFolderLike,
        paths_file: DataFileLike | None = None,
        limit: int = -1,
        skip: int = 0,
        file_progress: bool = False,
        doc_progress: bool = False,
        adapter: Callable | None = None,
        text_key: str = "text",
        id_key: str = "id",
        default_metadata: dict | None = None,
        recursive: bool = True,
        glob_pattern: str | None = "*.txt",
        shuffle_files: bool = False,
        add_file_path: bool = True,
        fallback_encoding: str = "cp1252",
    ) -> None:
        super().__init__(
            data_folder=data_folder,
            paths_file=paths_file,
            limit=limit,
            skip=skip,
            file_progress=file_progress,
            doc_progress=doc_progress,
            adapter=adapter,
            text_key=text_key,
            id_key=id_key,
            default_metadata=default_metadata,
            recursive=recursive,
            glob_pattern=glob_pattern,
            shuffle_files=shuffle_files,
            add_file_path=add_file_path,
        )
        self.fallback_encoding = fallback_encoding

    def read_file(self, filepath: str) -> DocumentsPipeline:
        """Lê um único arquivo .txt e produz um ``Document``."""
        with self.data_folder.open(filepath, mode="rb") as f:
            raw_bytes = f.read()

        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            self.stat_update("encoding_fallback")
            text = raw_bytes.decode(self.fallback_encoding, errors="replace")

        text = text.strip()
        if not text:
            self.stat_update("empty_txt")
            return

        doc = self.get_document_from_dict({self.text_key: text, self.id_key: filepath}, filepath, 0)
        if doc:
            yield doc


class CharAndDomainFilter(BaseFilter):
    """Filtra documentos por comprimento em caracteres e opcionalmente por domínios .br.

    Args:
        min_chars: Comprimento mínimo aceito (inclusive).
        max_chars: Comprimento máximo aceito (inclusive).
        only_br_domains: Quando True, mantém apenas documentos cuja URL termine em ``.br``.
        min_language_score: Limiar mínimo opcional para ``metadata["language_score"]``.
        min_int_score: Limiar mínimo opcional para ``metadata["int_score"]``.
        exclusion_writer: Writer opcional para registrar descartes.
    """

    name = "📏 Char & Domain Filter"

    def __init__(
        self,
        min_chars: int = 200,
        max_chars: int = 100_000,
        only_br_domains: bool = False,
        min_language_score: float = 0.0,
        min_int_score: float = 0.0,
        exclusion_writer: DiskWriter | None = None,
    ) -> None:
        super().__init__(exclusion_writer)
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.only_br_domains = only_br_domains
        self.min_language_score = min_language_score
        self.min_int_score = min_int_score

    def filter(self, doc: Document) -> bool | tuple[bool, str]:
        """Avalia regras de tamanho, domínio .br e scores de metadados."""
        n_chars = len(doc.text)
        if n_chars < self.min_chars:
            return False, "too_short_chars"
        if n_chars > self.max_chars:
            return False, "too_long_chars"

        if self.only_br_domains:
            url = str(doc.metadata.get("url", "")).lower()
            host = url.split("://", 1)[-1].split("/", 1)[0].split(":", 1)[0]
            if not host.endswith(".br"):
                return False, "non_br_domain"

        if self.min_language_score > 0.0:
            lang_score = doc.metadata.get("language_score")
            if lang_score is not None and float(lang_score) < self.min_language_score:
                return False, "low_language_score"

        if self.min_int_score > 0.0:
            int_score = doc.metadata.get("int_score")
            if int_score is not None and float(int_score) < self.min_int_score:
                return False, "low_int_score"

        return True


class PTBRC4QualityFilter(BaseFilter):
    """Filtro estilo C4 adaptado para português (PT-BR) usando ``AVISOS`` e ``TERMINAIS``.

    O ``C4QualityFilter`` padrão do DataTrove possui ``POLICY_SUBSTRINGS`` apenas em inglês
    e pontuação terminal fixa. Esta implementação remove linhas com avisos de cookies,
    privacidade, termos de uso e JavaScript em português/inglês, mantendo compatibilidade
    com as estatísticas e ``exclusion_writer`` do DataTrove.

    Args:
        exclusion_writer: Writer opcional para documentos descartados.
        split_paragraph: Se True, filtra por linha (``\\n``); se False, por sentença.
        remove_citations: Remove marcações estilo Wikipedia (``[1]``, ``[editar]``, ``[carece de fontes]``).
        filter_no_terminal_punct: Descarta linhas sem pontuação terminal em ``terminais``.
        min_num_sentences: Mínimo de sentenças restantes no documento (``-1`` desativa).
        min_words_per_line: Mínimo de palavras por linha (``-1`` desativa).
        max_word_length: Descarta linhas com palavra acima desse limite (``-1`` desativa).
        filter_lorem_ipsum: Descarta o documento inteiro se contiver ``lorem ipsum``.
        filter_curly_bracket: Descarta o documento inteiro se contiver ``{``.
        filter_avisos: Remove linhas que contenham qualquer expressão em ``avisos``.
        avisos: Substrings (em minúsculas) de avisos/boilerplate a remover por linha.
        terminais: Tupla de pontuações terminais aceitas.
        language: Idioma para quebra de sentenças (padrão ``"por"``).
    """

    name = "⛰ C4 Quality PT-BR"

    def __init__(
        self,
        exclusion_writer: DiskWriter | None = None,
        split_paragraph: bool = True,
        remove_citations: bool = True,
        filter_no_terminal_punct: bool = False,
        min_num_sentences: int = 5,
        min_words_per_line: int = 3,
        max_word_length: int = 1000,
        filter_lorem_ipsum: bool = True,
        filter_curly_bracket: bool = True,
        filter_avisos: bool = True,
        avisos: tuple[str, ...] = AVISOS,
        terminais: tuple[str, ...] = TERMINAIS,
        language: str = "por",
    ) -> None:
        super().__init__(exclusion_writer)
        self.split_paragraph = split_paragraph
        self.remove_citations = remove_citations
        self.filter_no_terminal_punct = filter_no_terminal_punct
        self.min_num_sentences = min_num_sentences
        self.min_words_per_line = min_words_per_line
        self.max_word_length = max_word_length
        self.filter_lorem_ipsum = filter_lorem_ipsum
        self.filter_curly_bracket = filter_curly_bracket
        self.filter_avisos = filter_avisos
        self.avisos = tuple(a.lower() for a in avisos)
        self.terminais = terminais
        self.language = language

    def filter(self, doc: Document) -> bool | tuple[bool, str]:
        """Filtra linhas boilerplate em PT-BR e valida o número mínimo de sentenças."""
        lines = doc.text.splitlines() if self.split_paragraph else split_into_sentences(doc.text, self.language)

        num_sentences = 0
        kept_lines: list[str] = []

        for line in lines:
            line = line.strip()
            if not line:
                continue
            words = line.split()
            self.stat_update("line-total")

            if self.max_word_length != -1 and any(len(word) > self.max_word_length for word in words):
                self.stat_update("line-filter-too_long_word")
                continue

            if self.remove_citations:
                line = _CITATION_REGEX.sub("", line).strip()

            if self.filter_no_terminal_punct and (not line.endswith(self.terminais) or line.endswith("...")):
                self.stat_update("line-filter-no_terminal_punc")
                continue

            if self.min_words_per_line != -1 and len(words) < self.min_words_per_line:
                self.stat_update("line-filter-too_few_words")
                continue

            line_l = line.lower()
            if self.filter_lorem_ipsum and "lorem ipsum" in line_l:
                return False, "lorem_ipsum"

            if self.filter_curly_bracket and "{" in line:
                return False, "curly_bracket"

            if self.filter_avisos and any(aviso in line_l for aviso in self.avisos):
                self.stat_update("line-filter-avisos")
                continue

            if self.min_num_sentences != -1:
                num_sentences += len(split_into_sentences(line, self.language)) if self.split_paragraph else 1

            kept_lines.append(line)
            self.stat_update("line-kept")

        if self.min_num_sentences != -1 and num_sentences < self.min_num_sentences:
            return False, "too_few_sentences"

        doc.text = ("\n" if self.split_paragraph else " ").join(kept_lines).strip()
        return True


def is_valid_cpf(num: str) -> bool:
    """Valida os dígitos verificadores de um CPF brasileiro de 11 dígitos."""
    digits = [int(c) for c in num]
    if len(digits) != 11 or len(set(digits)) == 1:
        return False
    for k in (9, 10):
        total = sum(digits[i] * (k + 1 - i) for i in range(k))
        if (total * 10 % 11) % 10 != digits[k]:
            return False
    return True


class BrazilianPIIFormatter(BaseFormatter):
    """Anonimiza dados pessoais brasileiros (e-mail, IPv4, CNPJ, CPF válido e telefone BR).

    Replica exatamente as regras da seção 11 de ``Pipeline_Dataset_1B_Colab.ipynb`` e registra
    contadores ``pii_email``, ``pii_ip``, ``pii_cnpj``, ``pii_cpf`` e ``pii_telefone`` no
    ``stats.json`` do DataTrove para alimentar automaticamente o ``DATASHEET.md``.

    Args:
        skip_numeric_for_code: Se True, pula CPF/CNPJ/telefone quando ``categoria == "codigo"``.
    """

    name = "🔒 Brazilian PII"

    def __init__(self, skip_numeric_for_code: bool = True) -> None:
        super().__init__()
        self.skip_numeric_for_code = skip_numeric_for_code

    def _replace(
        self,
        regex: re.Pattern,
        replacement: str,
        stat_key: str,
        text: str,
        predicate: Callable[[str], bool] | None = None,
    ) -> str:
        count = 0

        def _sub(match: re.Match) -> str:
            nonlocal count
            val = match.group(0)
            if predicate and not predicate(val):
                return val
            count += 1
            return replacement

        out = regex.sub(_sub, text)
        if count > 0:
            self.stat_update(stat_key, value=count)
        return out

    def format(self, text: str) -> str:
        """Anonimiza PII no texto aplicando todas as regras brasileiras."""
        text = self._replace(_RE_EMAIL, "email@exemplo.com", "pii_email", text)
        text = self._replace(_RE_IPV4, "192.0.2.1", "pii_ip", text)
        text = self._replace(_RE_CNPJ, "00.000.000/0000-00", "pii_cnpj", text)
        text = self._replace(_RE_CPF, "000.000.000-00", "pii_cpf", text)
        text = self._replace(_RE_CPF11, "000.000.000-00", "pii_cpf", text, predicate=is_valid_cpf)
        text = self._replace(_RE_TEL, "(00) 0000-0000", "pii_telefone", text)
        return text

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        """Executa anonimização preservando a exceção opcional para categoria ``codigo``."""
        for doc in data:
            self.stat_update("total")
            with self.track_time():
                if self.skip_numeric_for_code and doc.metadata.get("categoria") == "codigo":
                    text = self._replace(_RE_EMAIL, "email@exemplo.com", "pii_email", doc.text)
                    doc.text = self._replace(_RE_IPV4, "192.0.2.1", "pii_ip", text)
                else:
                    doc.text = self.format(doc.text)
            yield doc


def extract_word_ngrams(text: str, n: int = N_DESCONT) -> set[str]:
    """Extrai o conjunto de n-gramas de palavras em minúsculas (idêntico à seção 12 do Colab)."""
    words = _RE_WORD.findall(text.lower())
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _iter_strings_recursive(value: object):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _iter_strings_recursive(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _iter_strings_recursive(v)


def build_benchmark_ngrams_index(
    benchmarks: tuple[str, ...],
    output_folder: DataFolderLike,
    n: int = N_DESCONT,
    index_filename: str = "benchmark_ngrams.json.gz",
    status_filename: str = "benchmark_status.json",
) -> dict[str, str]:
    """Pré-computa as janelas de n-gramas dos benchmarks (ENEM, BLUEX, OAB) uma única vez.

    Salva ``benchmark_ngrams.json.gz`` e ``benchmark_status.json`` no GCS/local para que todos
    os workers Ray carreguem o índice sem sobrecarregar a API do Hugging Face Hub.

    Args:
        benchmarks: Tupla com nomes dos repositórios HF dos benchmarks.
        output_folder: Pasta de relatórios no GCS ou local.
        n: Tamanho dos n-gramas (padrão 13).
        index_filename: Nome do arquivo gzip contendo os n-gramas.
        status_filename: Nome do JSON de status (usado no ``DATASHEET.md``).

    Returns:
        Dicionário ``{repo: status_str}`` no mesmo formato da seção 12/18 do Colab.
    """
    import gzip

    from datasets import get_dataset_config_names, load_dataset

    ngrams_set: set[str] = set()
    bench_status: dict[str, str] = {}

    for repo in benchmarks:
        try:
            n_q = 0
            configs = get_dataset_config_names(repo) or [None]
            for cfg in configs:
                ds_dict = load_dataset(repo, cfg)
                splits = ds_dict.values() if isinstance(ds_dict, dict) else [ds_dict]
                for split in splits:
                    for row in split:
                        joined = " ".join(_iter_strings_recursive(row))
                        ngrams_set |= extract_word_ngrams(joined, n=n)
                        n_q += 1
            bench_status[repo] = f"ok, {n_q} questões"
        except Exception as exc:
            bench_status[repo] = f"NÃO VERIFICADO ({type(exc).__name__})"
            logger.warning(f"Falha ao baixar benchmark {repo}: {exc}")

    out_df = get_datafolder(output_folder)
    with out_df.open(index_filename, "wb") as raw_fh:
        with gzip.GzipFile(fileobj=raw_fh, mode="wb") as gz_fh:
            gz_fh.write(json.dumps({"n": n, "ngrams": sorted(ngrams_set)}, ensure_ascii=False).encode("utf-8"))

    with out_df.open(status_filename, "wt") as st_fh:
        json.dump(bench_status, st_fh, indent=2, ensure_ascii=False)

    logger.info(f"Índice de descontaminação salvo: {len(ngrams_set):,} janelas de {n}-gramas | {bench_status}")
    return bench_status


class BenchmarkDecontaminationFilter(BaseFilter):
    """Remove documentos que compartilham qualquer 13-grama com os benchmarks (ENEM, BLUEX, OAB).

    Args:
        index_folder: Pasta (GCS ou local) onde está o arquivo ``benchmark_ngrams.json.gz``.
        index_filename: Nome do arquivo de índice.
        n: Tamanho dos n-gramas (sobrescrito pelo valor salvo no índice).
        exclusion_writer: Writer opcional para registrar documentos contaminados.
    """

    name = "🧪 Benchmark Decontamination"

    def __init__(
        self,
        index_folder: DataFolderLike,
        index_filename: str = "benchmark_ngrams.json.gz",
        n: int = N_DESCONT,
        exclusion_writer: DiskWriter | None = None,
    ) -> None:
        super().__init__(exclusion_writer)
        self.index_folder = get_datafolder(index_folder)
        self.index_filename = index_filename
        self.n = n
        self._ngrams: set[str] | None = None

    def _load_ngrams(self) -> set[str]:
        if self._ngrams is None:
            import gzip

            if not self.index_folder.isfile(self.index_filename):
                logger.warning(f"Índice de descontaminação {self.index_filename} não encontrado; filtro inativo.")
                self._ngrams = set()
            else:
                with self.index_folder.open(self.index_filename, "rb") as raw_fh:
                    with gzip.GzipFile(fileobj=raw_fh, mode="rb") as gz_fh:
                        payload = json.loads(gz_fh.read().decode("utf-8"))
                self.n = int(payload.get("n", self.n))
                self._ngrams = set(payload.get("ngrams", []))
                logger.info(f"Carregadas {len(self._ngrams):,} janelas de {self.n}-gramas para descontaminação.")
        return self._ngrams

    def filter(self, doc: Document) -> bool | tuple[bool, str]:
        """Descarta o documento se houver interseção de n-gramas com os benchmarks."""
        bench_ngrams = self._load_ngrams()
        if not bench_ngrams:
            return True
        if not bench_ngrams.isdisjoint(extract_word_ngrams(doc.text, n=self.n)):
            return False, "contaminacao"
        return True


class DeterministicSplitFilter(BaseFilter):
    """Divide documentos em ``train`` e ``val`` de forma determinística pelo hash do ID.

    Usar um split por hash antes da repetição de épocas evita vazamento entre treino e validação.

    Args:
        keep_split: ``"train"`` ou ``"val"``.
        val_fraction: Fração aproximada destinada à validação (ex.: ``0.01`` = 1%).
        seed: Semente misturada ao hash para reprodutibilidade.
        exclusion_writer: Writer opcional (pode ser usado para gravar o outro split na mesma passada!).
    """

    name = "✂️ Deterministic Split"

    def __init__(
        self,
        keep_split: str = "train",
        val_fraction: float = 0.01,
        seed: int = 42,
        exclusion_writer: DiskWriter | None = None,
    ) -> None:
        if keep_split not in ("train", "val"):
            raise ValueError(f"keep_split deve ser 'train' ou 'val', recebido: {keep_split!r}")
        super().__init__(exclusion_writer)
        self.keep_split = keep_split
        self.val_fraction = val_fraction
        self.seed = seed

    def filter(self, doc: Document) -> bool | tuple[bool, str]:
        """Retorna True se o documento pertence ao split selecionado."""
        key = f"{self.seed}:{doc.metadata.get('fonte', '')}:{doc.id}".encode("utf-8", errors="ignore")
        digest = hashlib.blake2b(key, digest_size=8).digest()
        value = int.from_bytes(digest, "little") / (1 << 64)
        is_val = value < self.val_fraction
        if self.keep_split == "val":
            return True if is_val else (False, "train_split")
        return (False, "val_split") if is_val else True


class GCSDocumentTokenizer(DocumentTokenizer):
    """Extensão do ``DocumentTokenizer`` que aceita ``tokenizer.json`` em URI ``gs://`` ou local.

    O ``load_tokenizer`` nativo do DataTrove aceita apenas caminho local ou repo do HF Hub.
    Esta subclasse baixa o ``tokenizer.json`` remoto uma única vez para ``local_working_dir``
    (usando lock simples por processo/arquivo temporário atômico) antes de tokenizar.

    Args:
        output_folder: Pasta de saída dos arquivos ``.ds`` e ``.ds.index`` (local ou ``gs://``).
        tokenizer_uri: Caminho local ou URI ``gs://.../tokenizer.json``.
        local_working_dir: Diretório em SSD local para shuffling rápido e cache do tokenizer.
        **kwargs: Argumentos repassados ao ``DocumentTokenizer``.
    """

    def __init__(
        self,
        output_folder: DataFolderLike,
        tokenizer_uri: str,
        local_working_dir: DataFolderLike | None = None,
        **kwargs,
    ) -> None:
        self.tokenizer_uri = tokenizer_uri
        # Inicializa com o URI; resolvido para caminho local em _ensure_local_tokenizer()
        super().__init__(
            output_folder=output_folder,
            tokenizer_name_or_path=tokenizer_uri,
            local_working_dir=local_working_dir,
            **kwargs,
        )

    def _ensure_local_tokenizer(self) -> str:
        """Garante que o arquivo tokenizer.json exista localmente neste worker."""
        if os.path.isfile(self.tokenizer_uri):
            return self.tokenizer_uri

        if "://" not in self.tokenizer_uri:
            # Provável nome de repositório no HF Hub
            return self.tokenizer_uri

        cache_dir = Path(self.local_working_dir.path) if self.local_working_dir else Path(tempfile.gettempdir())
        cache_dir.mkdir(parents=True, exist_ok=True)
        local_tok = cache_dir / "cached_tokenizer.json"

        if not local_tok.exists():
            parent_uri, filename = self.tokenizer_uri.rsplit("/", 1)
            folder = get_datafolder(parent_uri)
            tmp_path = cache_dir / f"cached_tokenizer.{os.getpid()}.tmp"
            with folder.open(filename, "rb") as src, open(tmp_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            os.replace(tmp_path, local_tok)

        return str(local_tok)

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        """Resolve o tokenizer no disco local e executa a tokenização + shuffling."""
        self.tokenizer_name_or_path = self._ensure_local_tokenizer()
        # Limpa cache da cached_property caso já tenha sido acessada
        self.__dict__.pop("tokenizer", None)
        self.__dict__.pop("token_size", None)
        self.__dict__.pop("token_format", None)
        return super().run(data, rank=rank, world_size=world_size)


class _SliceTokenStream:
    """Leitor sequencial em streaming sobre os arquivos ``.ds``/``.ds.index`` locais de uma fatia.

    Suporta múltiplas épocas (reembaralhando a ordem dos shards a cada época) com leituras
    puramente sequenciais em disco NVMe/SSD.
    """

    def __init__(self, slice_dir: Path, token_size: int, seed: int) -> None:
        self.slice_dir = slice_dir
        self.token_size = token_size
        self.rng = default_rng(seed)
        self.ds_files = sorted(slice_dir.glob("*.ds"))
        if not self.ds_files:
            raise FileNotFoundError(f"Nenhum arquivo .ds encontrado em {slice_dir}")

        self.file_doc_ends: dict[Path, np.ndarray] = {}
        self.available_tokens: int = 0
        for ds_path in self.ds_files:
            idx_path = Path(f"{ds_path}.index")
            if idx_path.exists():
                ends = np.fromfile(idx_path, dtype=np.uint64)
            else:
                n_toks = ds_path.stat().st_size // token_size
                ends = np.array([n_toks], dtype=np.uint64) if n_toks > 0 else np.array([], dtype=np.uint64)
            if len(ends) > 0:
                self.file_doc_ends[ds_path] = ends
                self.available_tokens += int(ends[-1])

        self.valid_files = [p for p in self.ds_files if p in self.file_doc_ends]
        if not self.valid_files or self.available_tokens == 0:
            raise ValueError(f"Fatia em {slice_dir} não contém tokens válidos.")

        self._order: list[Path] = []
        self._file_idx: int = 0
        self._doc_idx: int = 0
        self._prev_end: int = 0
        self._fh = None
        self._open_next_epoch()

    def _open_next_epoch(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        self._order = [self.valid_files[i] for i in self.rng.permutation(len(self.valid_files))]
        self._file_idx = 0
        self._open_current_file()

    def _open_current_file(self) -> None:
        if self._fh is not None:
            self._fh.close()
        self._fh = open(self._order[self._file_idx], "rb", buffering=4 * 1024 * 1024)
        self._doc_idx = 0
        self._prev_end = 0

    def read_chunk_aligned(self, min_tokens: int = 4096, max_tokens: int | None = None) -> tuple[bytes, int]:
        """Lê um ou mais documentos inteiros (alinhados no EOS) até atingir ``min_tokens``.

        Args:
            min_tokens: Alvo mínimo de tokens por bloco lido (para amortizar I/O e misturar bem).
            max_tokens: Teto rígido de tokens a retornar (trunca apenas na última gravação do arquivo).

        Returns:
            Tupla ``(raw_bytes, num_tokens)``.
        """
        buf = bytearray()
        collected = 0
        target = min_tokens if max_tokens is None else min(min_tokens, max_tokens)

        while collected < target:
            current_path = self._order[self._file_idx]
            ends = self.file_doc_ends[current_path]

            if self._doc_idx >= len(ends):
                self._file_idx += 1
                if self._file_idx >= len(self._order):
                    self._open_next_epoch()
                else:
                    self._open_current_file()
                continue

            doc_end = int(ends[self._doc_idx])
            doc_tokens = doc_end - self._prev_end
            self._doc_idx += 1
            self._prev_end = doc_end

            if doc_tokens <= 0:
                continue

            raw = self._fh.read(doc_tokens * self.token_size)
            if max_tokens is not None and collected + doc_tokens > max_tokens:
                needed = max_tokens - collected
                buf.extend(raw[: needed * self.token_size])
                collected += needed
                break

            buf.extend(raw)
            collected += doc_tokens

        return bytes(buf), collected

    def close(self) -> None:
        """Fecha o descritor de arquivo aberto."""
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def compute_token_budgets(
    available_tokens: dict[str, int],
    weights: dict[str, float],
    max_epochs: dict[str, int],
    target_tokens: int,
) -> dict[str, int]:
    """Calcula a cota exata de tokens por fatia respeitando pesos e ``max_epocas``.

    Caso alguma fatia atinja seu teto ``available_tokens * max_epocas``, o déficit é
    redistribuído proporcionalmente entre as fatias que ainda possuem folga.

    Args:
        available_tokens: Tokens únicos disponíveis por fatia.
        weights: Pesos relativos desejados (normalizados automaticamente).
        max_epochs: Máximo de épocas permitido por fatia.
        target_tokens: Total de tokens desejado no arquivo ``.bin`` final.

    Returns:
        Dicionário ``{fatia: tokens_alocados}``.
    """
    active = {k: float(w) for k, w in weights.items() if w > 0 and available_tokens.get(k, 0) > 0}
    if not active:
        raise ValueError("Nenhuma fatia com peso > 0 possui tokens disponíveis.")

    caps = {k: available_tokens[k] * max_epochs.get(k, 1) for k in active}
    total_cap = sum(caps.values())
    if total_cap < target_tokens:
        logger.warning(
            f"Capacidade total respeitando max_epocas ({total_cap:,} tokens) é menor que o alvo "
            f"({target_tokens:,} tokens). O arquivo final conterá {total_cap:,} tokens."
        )
        return caps

    allocated: dict[str, int] = {k: 0 for k in active}
    remaining = target_tokens
    uncapped = set(active.keys())

    while remaining > 0 and uncapped:
        w_sum = sum(active[k] for k in uncapped)
        newly_capped = set()
        round_allocated = 0

        for k in list(uncapped):
            share = int(remaining * (active[k] / w_sum))
            room = caps[k] - allocated[k]
            if share >= room:
                allocated[k] = caps[k]
                round_allocated += room
                newly_capped.add(k)
            else:
                allocated[k] += share
                round_allocated += share

        remaining -= round_allocated
        uncapped -= newly_capped

        # Ajuste de arredondamento inteiro (<= len(uncapped) tokens)
        if not newly_capped and remaining > 0 and uncapped:
            for k in sorted(uncapped, key=lambda x: active[x], reverse=True):
                if remaining <= 0:
                    break
                if allocated[k] < caps[k]:
                    add = min(remaining, caps[k] - allocated[k])
                    allocated[k] += add
                    remaining -= add
            break

    return allocated


class WeightedBinMerger(PipelineStep):
    """Combina shards ``.ds`` de múltiplas fatias em um único arquivo ``.bin`` (``uint16``).

    Projetado para rodar em um único nó high-memory com Local SSD (``tasks=1``):
    1. Baixa os shards ``.ds`` e ``.ds.index`` das fatias do GCS para disco local em paralelo.
    2. Calcula o orçamento exato de tokens respeitando pesos e ``max_epocas``.
    3. Intercala blocos alinhados em fronteiras de documento (EOS) de todas as fatias,
       escrevendo sequencialmente ``<output_filename>`` (ex.: ``train.bin``, ``val.bin``, ``anneal.bin``).
    4. Envia o arquivo ``.bin`` final e ``<output_filename>.manifest.json`` para o GCS.

    Args:
        slice_folders: Mapeamento ``{nome_fatia: uri_pasta_ds}``.
        weights: Pesos de mistura por fatia (ex.: ``FATIAS`` ou ``PESOS_ANNEAL``).
        max_epochs: Número máximo de épocas permitido por fatia.
        target_tokens: Total de tokens desejado no arquivo ``.bin`` final.
        output_folder: Pasta destino final (ex.: ``gs://bucket/run_name``).
        output_filename: Nome do arquivo binário (ex.: ``train.bin``, ``val.bin``, ``anneal.bin``).
        local_working_dir: Diretório em SSD local com espaço suficiente (~150 GB para 20B).
        token_size: Bytes por token (2 para ``uint16``, vocab <= 65536).
        chunk_tokens: Tamanho aproximado de cada bloco intercalado por fatia (em tokens).
        seed: Semente para amostragem reprodutível.
        download_workers: Threads paralelas para baixar shards do GCS para SSD local.
        upload_block_size: Tamanho do bloco de upload fsspec/GCS (padrão 64 MB).
    """

    type = "🔢 - TOKENIZER"
    name = "🧬 Weighted Bin Merger"

    def __init__(
        self,
        slice_folders: dict[str, DataFolderLike],
        weights: dict[str, float],
        max_epochs: dict[str, int],
        target_tokens: int,
        output_folder: DataFolderLike,
        output_filename: str,
        local_working_dir: str,
        tokenizer_uri: str | None = None,
        token_size: int = 2,
        chunk_tokens: int = 8192,
        seed: int = 42,
        download_workers: int = 16,
        upload_block_size: int = 64 * 1024 * 1024,
    ) -> None:
        super().__init__()
        self.slice_folders = {k: get_datafolder(v) for k, v in slice_folders.items()}
        self.weights = weights
        self.max_epochs = max_epochs
        self.target_tokens = target_tokens
        self.output_folder = get_datafolder(output_folder)
        self.output_filename = output_filename
        self.local_working_dir = local_working_dir
        self.tokenizer_uri = tokenizer_uri
        self.token_size = token_size
        self.chunk_tokens = chunk_tokens
        self.seed = seed
        self.download_workers = download_workers
        self.upload_block_size = upload_block_size

    def _compute_tokenizer_sha(self) -> str | None:
        """Calcula o SHA-256 do ``tokenizer.json`` (local ou ``gs://``)."""
        if not self.tokenizer_uri:
            return None
        if os.path.isfile(self.tokenizer_uri):
            return hashlib.sha256(Path(self.tokenizer_uri).read_bytes()).hexdigest()
        if "://" in self.tokenizer_uri:
            parent_uri, filename = self.tokenizer_uri.rsplit("/", 1)
            folder = get_datafolder(parent_uri)
            with folder.open(filename, "rb") as fh:
                return hashlib.sha256(fh.read()).hexdigest()
        return None

    def _download_slice(self, slice_name: str, remote_folder, local_dir: Path) -> None:
        """Baixa arquivos ``.ds`` e ``.ds.index`` de uma fatia para disco local."""
        local_dir.mkdir(parents=True, exist_ok=True)
        files = remote_folder.list_files(glob_pattern="*.ds") + remote_folder.list_files(glob_pattern="*.ds.index")
        if not files:
            logger.warning(f"Nenhum arquivo .ds encontrado para fatia '{slice_name}' em {remote_folder.path}")
            return

        def _fetch_one(rel_path: str) -> None:
            dst = local_dir / Path(rel_path).name
            if dst.exists():
                return
            tmp = local_dir / f".{Path(rel_path).name}.tmp"
            with remote_folder.open(rel_path, "rb") as src, open(tmp, "wb") as out:
                shutil.copyfileobj(src, out, length=8 * 1024 * 1024)
            os.replace(tmp, dst)

        logger.info(f"Baixando {len(files)} arquivos da fatia '{slice_name}' para {local_dir}...")
        with ThreadPoolExecutor(max_workers=self.download_workers) as pool:
            list(pool.map(_fetch_one, files))

    def run(self, data: DocumentsPipeline = None, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        """Executa a mistura ponderada e grava o arquivo ``.bin`` final."""
        assert world_size == 1, "WeightedBinMerger deve executar com tasks=1 (world_size=1)."

        work_root = Path(self.local_working_dir) / f"merge_{self.output_filename.replace('.', '_')}"
        shards_root = work_root / "shards"
        work_root.mkdir(parents=True, exist_ok=True)

        streams: dict[str, _SliceTokenStream] = {}
        available: dict[str, int] = {}

        try:
            for idx, (slice_name, weight) in enumerate(self.weights.items()):
                if weight <= 0 or slice_name not in self.slice_folders:
                    continue
                local_slice_dir = shards_root / slice_name
                self._download_slice(slice_name, self.slice_folders[slice_name], local_slice_dir)
                if not list(local_slice_dir.glob("*.ds")):
                    continue
                stream = _SliceTokenStream(local_slice_dir, token_size=self.token_size, seed=self.seed + idx)
                streams[slice_name] = stream
                available[slice_name] = stream.available_tokens
                logger.info(f"Fatia '{slice_name}': {stream.available_tokens:,} tokens únicos disponíveis.")

            budgets = compute_token_budgets(available, self.weights, self.max_epochs, self.target_tokens)
            total_planned = sum(budgets.values())
            logger.info(f"Orçamento final para {self.output_filename}: {total_planned:,} tokens -> {budgets}")

            remaining = dict(budgets)
            written_by_slice = {k: 0 for k in budgets}
            rng = default_rng(self.seed)

            local_bin_path = work_root / self.output_filename
            total_written = 0
            bin_hasher = hashlib.sha256()

            with open(local_bin_path, "wb", buffering=16 * 1024 * 1024) as out_fh:
                while True:
                    active_names = [k for k, rem in remaining.items() if rem > 0]
                    if not active_names:
                        break

                    rem_counts = np.array([remaining[k] for k in active_names], dtype=np.float64)
                    probs = rem_counts / rem_counts.sum()
                    chosen = active_names[int(rng.choice(len(active_names), p=probs))]

                    rem_for_chosen = remaining[chosen]
                    raw_bytes, n_toks = streams[chosen].read_chunk_aligned(
                        min_tokens=self.chunk_tokens,
                        max_tokens=rem_for_chosen,
                    )
                    out_fh.write(raw_bytes)
                    bin_hasher.update(raw_bytes)

                    remaining[chosen] -= n_toks
                    written_by_slice[chosen] += n_toks
                    total_written += n_toks
                    self.stat_update("tokens_written", value=n_toks)
                    self.stat_update(f"tokens_{chosen}", value=n_toks)

            # Verificação básica de integridade binária (tamanho exato em bytes)
            actual_bytes = local_bin_path.stat().st_size
            expected_bytes = total_written * self.token_size
            assert actual_bytes == expected_bytes, (
                f"Inconsistência de tamanho em {local_bin_path}: {actual_bytes} != {expected_bytes}"
            )
            bin_sha256 = bin_hasher.hexdigest()
            tokenizer_sha = self._compute_tokenizer_sha()

            # Upload do .bin para destino final (GCS ou local)
            logger.info(
                f"Enviando {self.output_filename} ({actual_bytes / (1024**3):.2f} GiB, {total_written:,} tokens) "
                f"para {self.output_folder.path}..."
            )
            with (
                open(local_bin_path, "rb", buffering=16 * 1024 * 1024) as src,
                self.output_folder.open(self.output_filename, "wb", block_size=self.upload_block_size) as dst,
            ):
                shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)

            # Salva <split>_meta.json no formato exato exigido pelo notebook de treino (seção 17)
            split_stem = self.output_filename.removesuffix(".bin")
            split_meta = {
                "tokens": total_written,
                "sha256": bin_sha256,
                "tokenizer_sha": tokenizer_sha,
            }
            with self.output_folder.open(f"{split_stem}_meta.json", "wt") as sm_fh:
                json.dump(split_meta, sm_fh)

            manifest = {
                "filename": self.output_filename,
                "dtype": "uint16" if self.token_size == 2 else "uint32",
                "token_size_bytes": self.token_size,
                "total_tokens": total_written,
                "total_bytes": actual_bytes,
                "sha256": bin_sha256,
                "tokenizer_sha": tokenizer_sha,
                "target_tokens": self.target_tokens,
                "slices": {
                    k: {
                        "tokens": written_by_slice[k],
                        "unicos": available[k],
                        "epocas": round(written_by_slice[k] / available[k], 2),
                        "available_unique_tokens": available[k],
                        "written_tokens": written_by_slice[k],
                        "effective_epochs": round(written_by_slice[k] / available[k], 4),
                        "effective_weight": round(written_by_slice[k] / total_written, 4) if total_written else 0.0,
                        "max_epochs": self.max_epochs.get(k, 1),
                    }
                    for k in written_by_slice
                },
            }
            manifest_name = f"{self.output_filename}.manifest.json"
            with self.output_folder.open(manifest_name, "wt") as mf:
                json.dump(manifest, mf, indent=2, ensure_ascii=False)

            logger.success(
                f"Concluído {self.output_filename}: {total_written:,} tokens | sha256={bin_sha256[:16]}..."
            )
        finally:
            for stream in streams.values():
                stream.close()
            shutil.rmtree(work_root, ignore_errors=True)


def verify_bin_file(path: str | Path, vocab_size: int = 32_000, sample_tokens: int = 100_000) -> dict[str, int]:
    """Valida um arquivo ``.bin`` (``uint16``) verificando tamanho múltiplo de 2 e faixa de IDs.

    Args:
        path: Caminho local do arquivo ``.bin``.
        vocab_size: Tamanho do vocabulário esperado.
        sample_tokens: Quantos tokens do início/fim inspecionar.

    Returns:
        Dicionário com ``total_tokens``, ``min_id`` e ``max_id``.
    """
    file_path = Path(path)
    size_bytes = file_path.stat().st_size
    if size_bytes % 2 != 0:
        raise ValueError(f"Arquivo {file_path} tem {size_bytes} bytes (não é múltiplo de 2 para uint16).")

    mm = np.memmap(file_path, dtype=np.uint16, mode="r")
    total_tokens = int(len(mm))
    if total_tokens == 0:
        return {"total_tokens": 0, "min_id": -1, "max_id": -1}

    head = mm[: min(sample_tokens, total_tokens)]
    tail = mm[max(0, total_tokens - sample_tokens) :]
    min_id = int(min(head.min(), tail.min()))
    max_id = int(max(head.max(), tail.max()))
    if max_id >= vocab_size:
        raise ValueError(f"Token ID fora do vocabulário em {file_path}: max_id={max_id} >= vocab_size={vocab_size}")
    return {"total_tokens": total_tokens, "min_id": min_id, "max_id": max_id}


def pack_local_txt_folder_to_jsonl(
    txt_folder: str | Path,
    output_folder: str | Path,
    docs_per_shard: int = 10_000,
    fallback_encoding: str = "cp1252",
) -> int:
    """Empacota muitos arquivos ``.txt`` locais em shards ``.jsonl.gz`` antes do upload para o GCS.

    Útil quando ``DS_STJ`` contém dezenas/centenas de milhares de ``.txt`` pequenos, evitando
    milhares de chamadas de API individuais no GCS.

    Args:
        txt_folder: Diretório local com arquivos ``.txt``.
        output_folder: Diretório de saída para os shards ``.jsonl.gz``.
        docs_per_shard: Quantidade de documentos por shard.
        fallback_encoding: Codificação de fallback caso UTF-8 falhe.

    Returns:
        Total de documentos empacotados.
    """
    import gzip

    src = Path(txt_folder)
    dst = Path(output_folder)
    dst.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(src.rglob("*.txt"))
    total = 0
    shard_idx = 0
    in_shard = 0
    out_fh = None

    try:
        for txt_path in txt_files:
            raw = txt_path.read_bytes()
            try:
                text = raw.decode("utf-8-sig").strip()
            except UnicodeDecodeError:
                text = raw.decode(fallback_encoding, errors="replace").strip()
            if not text:
                continue

            if out_fh is None or in_shard >= docs_per_shard:
                if out_fh is not None:
                    out_fh.close()
                out_fh = gzip.open(dst / f"shard_{shard_idx:05d}.jsonl.gz", "wt", encoding="utf-8")
                shard_idx += 1
                in_shard = 0

            rel_id = str(txt_path.relative_to(src)).replace("\\", "/")
            record = {"id": rel_id, "text": text, "metadata": {"file_path": rel_id}}
            out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            in_shard += 1
            total += 1
    finally:
        if out_fh is not None:
            out_fh.close()

    logger.info(f"Empacotados {total:,} arquivos .txt em {shard_idx} shards .jsonl.gz em {dst}.")
    return total


# Garante compatibilidade explícita de struct para testes/diagnóstico
_UINT16_STRUCT = struct.Struct("<H")
