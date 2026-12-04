"""Testes unitários e end-to-end locais do pipeline PT-BR (DataTrove -> .bin uint16)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from datatrove.data import Document
from datatrove.executor import LocalPipelineExecutor
from datatrove.pipeline.filters import GopherQualityFilter
from datatrove.pipeline.readers import JsonlReader
from datatrove.pipeline.writers import JsonlWriter

from gcp_ptbr_pipeline.config import (
    AVISOS,
    FONTES,
    PT_STOP_WORDS,
    TERMINAIS,
    PipelineSettings,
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
    compute_token_budgets,
    extract_word_ngrams,
    pack_local_txt_folder_to_jsonl,
    verify_bin_file,
)
from gcp_ptbr_pipeline.report import generate_datasheet_and_manifest
from gcp_ptbr_pipeline.train_tokenizer import train_bpe_tokenizer


SAMPLE_PT_TEXT = (
    "O Superior Tribunal de Justiça decidiu, em sessão plenária realizada em Brasília, "
    "que a interpretação sistemática do Código de Processo Civil exige fundamentação "
    "adequada nas decisões judiciais. Trata-se de entendimento consolidado pela corte "
    "para garantir segurança jurídica e previsibilidade aos jurisdicionados em todo o país. "
    "Além disso, o acórdão destacou que os recursos especiais devem observar os requisitos "
    "formais previstos na legislação vigente e na jurisprudência dominante do tribunal."
)


class TestGCPPTBRPipeline(unittest.TestCase):
    """Valida leitura de .txt, filtros PT-BR, split, tokenizer e geração dos .bin."""

    def test_txt_reader_utf8_and_cp1252(self) -> None:
        """TxtReader lê UTF-8 (com BOM) e faz fallback cp1252 ignorando arquivos vazios."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "decisao_utf8.txt").write_bytes(f"\ufeffDecisão em UTF-8: {SAMPLE_PT_TEXT}".encode("utf-8"))
            (root / "acordao_cp1252.txt").write_bytes(f"Acórdão cp1252: {SAMPLE_PT_TEXT}".encode("cp1252"))
            (root / "vazio.txt").write_text("   \n\t  ", encoding="utf-8")

            reader = TxtReader(str(root), default_metadata={"categoria": "local"})
            docs = list(reader.run(rank=0, world_size=1))

            self.assertEqual(len(docs), 2)
            texts = {d.id: d.text for d in docs}
            self.assertTrue(texts["decisao_utf8.txt"].startswith("Decisão em UTF-8:"))
            self.assertTrue(texts["acordao_cp1252.txt"].startswith("Acórdão cp1252:"))
            for d in docs:
                self.assertEqual(d.metadata["categoria"], "local")

    def test_pack_local_txt_folder_to_jsonl(self) -> None:
        """Empacotador converte .txt locais em .jsonl.gz legível pelo JsonlReader."""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "txt"
            out = Path(tmp) / "packed"
            src.mkdir()
            for i in range(5):
                (src / f"doc_{i}.txt").write_bytes(f"Acórdão número {i}. {SAMPLE_PT_TEXT}".encode("cp1252"))

            count = pack_local_txt_folder_to_jsonl(src, out, docs_per_shard=2)
            self.assertEqual(count, 5)
            shards = sorted(out.glob("*.jsonl.gz"))
            self.assertEqual(len(shards), 3)

            docs = list(JsonlReader(str(out)).run(rank=0, world_size=1))
            self.assertEqual(len(docs), 5)

    def test_char_domain_and_gopher_pt_filters(self) -> None:
        """CharAndDomainFilter e GopherQualityFilter (com PT_STOP_WORDS) aceitam texto PT-BR válido."""
        f_dom = CharAndDomainFilter(min_chars=100, max_chars=5000, only_br_domains=True, min_language_score=0.8)
        doc_br = Document(
            text=SAMPLE_PT_TEXT,
            id="1",
            metadata={"url": "https://www.stj.jus.br/decisao/1", "language_score": 0.95},
        )
        doc_com = Document(
            text=SAMPLE_PT_TEXT,
            id="2",
            metadata={"url": "https://example.com/post", "language_score": 0.95},
        )
        doc_short = Document(text="Muito curto.", id="3", metadata={"url": "https://site.com.br"})

        self.assertIs(f_dom.filter(doc_br), True)
        self.assertEqual(f_dom.filter(doc_com), (False, "non_br_domain"))
        self.assertEqual(f_dom.filter(doc_short), (False, "too_short_chars"))

        # GopherQualityFilter com PT_STOP_WORDS deve manter texto PT-BR (enquanto default em inglês descartaria)
        gopher_pt = GopherQualityFilter(language="por", stop_words=PT_STOP_WORDS)
        gopher_en_default = GopherQualityFilter(language="por")
        self.assertIs(gopher_pt.filter(doc_br), True)
        self.assertEqual(gopher_en_default.filter(doc_br), (False, "gopher_enough_stop_words"))

    def test_ptbr_c4_quality_filter_removes_avisos(self) -> None:
        """PTBRC4QualityFilter remove linhas de cookies/privacidade/JavaScript em PT-BR e preserva texto útil."""
        c4_pt = PTBRC4QualityFilter(
            language="por",
            filter_no_terminal_punct=False,
            min_num_sentences=3,
            avisos=AVISOS,
            terminais=TERMINAIS,
        )
        doc = Document(
            text=(
                "Usamos cookies para melhorar sua experiência de navegação.\n"
                "Confira nossa política de privacidade e termos de uso antes de continuar.\n"
                "Ative o JavaScript no seu navegador para visualizar esta página.\n"
                f"{SAMPLE_PT_TEXT}\n"
                "O tribunal reafirmou a tese em julgamento unânime nesta semana."
            ),
            id="web_1",
        )
        self.assertIs(c4_pt.filter(doc), True)
        self.assertNotIn("cookies", doc.text.lower())
        self.assertNotIn("política de privacidade", doc.text.lower())
        self.assertNotIn("javascript", doc.text.lower())
        self.assertIn("Superior Tribunal de Justiça", doc.text)

        doc_only_notice = Document(
            text="Aceitar cookies e política de cookies do site.\nTermos de uso atualizados.",
            id="web_2",
        )
        self.assertEqual(c4_pt.filter(doc_only_notice), (False, "too_few_sentences"))

    def test_deterministic_split_no_leakage(self) -> None:
        """DeterministicSplitFilter separa train/val sem interseção e de modo reprodutível."""
        splitter = DeterministicSplitFilter(keep_split="train", val_fraction=0.2, seed=42)
        docs = [Document(text=SAMPLE_PT_TEXT, id=f"doc-{i}", metadata={"fonte": "test"}) for i in range(200)]

        train_ids = {d.id for d in docs if splitter.filter(d) is True}
        val_ids = {d.id for d in docs if splitter.filter(d) is not True}

        self.assertEqual(len(train_ids & val_ids), 0)
        self.assertEqual(len(train_ids | val_ids), 200)
        self.assertGreater(len(val_ids), 15)
        self.assertLess(len(val_ids), 70)

        # Segunda instância com mesma seed gera exatamente o mesmo split
        splitter2 = DeterministicSplitFilter(keep_split="val", val_fraction=0.2, seed=42)
        val_ids_2 = {d.id for d in docs if splitter2.filter(d) is True}
        self.assertEqual(val_ids, val_ids_2)

    def test_compute_token_budgets_with_epoch_cap(self) -> None:
        """compute_token_budgets respeita max_epocas e redistribui déficit para fatias com folga."""
        available = {"web_pt_alta": 50_000, "especialista_pt": 1_000, "local": 500}
        weights = {"web_pt_alta": 0.55, "especialista_pt": 0.35, "local": 0.10}
        max_epochs = {"web_pt_alta": 4, "especialista_pt": 4, "local": 4}

        budgets = compute_token_budgets(available, weights, max_epochs, target_tokens=20_000)
        self.assertEqual(sum(budgets.values()), 20_000)
        # especialista_pt limitado a 1_000 * 4 = 4_000 (desejava 7_000)
        self.assertEqual(budgets["especialista_pt"], 4_000)
        # local limitado a 500 * 4 = 2_000 (igual ao desejado)
        self.assertEqual(budgets["local"], 2_000)
        # web_pt_alta absorve o restante: 14_000
        self.assertEqual(budgets["web_pt_alta"], 14_000)

    def test_compute_source_doc_limit_auto_cap(self) -> None:
        """Teto automático limita fineweb2_pt proporcionalmente a TRAIN_TOKENS * peso * 2.2 sem cortar fontes jurídicas."""
        fw2 = next(s for s in FONTES if s.nome == "fineweb2_pt")
        legal = next(s for s in FONTES if s.nome == "LegalPT_dedup")

        settings_completo = PipelineSettings(mode="completo", use_auto_cap=True)
        fw2_limit = compute_source_doc_limit(fw2, settings_completo)
        # (20B*0.55 + 200M*0.55 + 2B*0.10) * 2.2 / 600 = 41_470_000 docs
        self.assertEqual(fw2_limit, 41_470_000)
        # Fontes jurídicas/curadas não sofrem corte no modo completo
        self.assertEqual(compute_source_doc_limit(legal, settings_completo), -1)

        # Com --no-auto-cap, lê tudo (-1)
        settings_no_cap = PipelineSettings(mode="completo", use_auto_cap=False)
        self.assertEqual(compute_source_doc_limit(fw2, settings_no_cap), -1)

        # Modo medio (~1.03M docs para 500M tokens)
        settings_medio = PipelineSettings(mode="medio", use_auto_cap=True)
        self.assertEqual(compute_source_doc_limit(fw2, settings_medio), 1_036_750)

    def test_brazilian_pii_and_benchmark_decontamination(self) -> None:
        """BrazilianPIIFormatter mascara CPF válido/CNPJ/tel/email/IP e BenchmarkDecontaminationFilter remove 13-gramas."""
        import gzip

        pii = BrazilianPIIFormatter()
        doc = Document(
            text=(
                "Fale com joana.silva@gmail.com ou (11) 98765-4321. "
                "CPF 529.982.247-25 e sem pontuação 52998224725, CNPJ 12.345.678/0001-95, "
                "servidor 200.147.3.10, pedido 12345678901."
            ),
            id="pii_1",
            metadata={"categoria": "web_pt"},
        )
        out = list(pii.run([doc]))[0]
        self.assertIn("email@exemplo.com", out.text)
        self.assertIn("(00) 0000-0000", out.text)
        self.assertIn("000.000.000-00", out.text)
        self.assertIn("00.000.000/0000-00", out.text)
        self.assertIn("192.0.2.1", out.text)
        # 12345678901 não é CPF válido — deve permanecer intacto!
        self.assertIn("12345678901", out.text)
        self.assertEqual(pii.stats["pii_cpf"].total, 2)
        self.assertEqual(pii.stats["pii_email"].total, 1)

        with tempfile.TemporaryDirectory() as tmp:
            bench_text = "questao oficial do exame nacional do ensino medio sobre interpretacao sistematica do codigo civil"
            ngrams = sorted(extract_word_ngrams(bench_text, n=13))
            self.assertGreater(len(ngrams), 0)
            with gzip.open(Path(tmp) / "benchmark_ngrams.json.gz", "wt", encoding="utf-8") as fh:
                json.dump({"n": 13, "ngrams": ngrams}, fh)

            decont = BenchmarkDecontaminationFilter(index_folder=tmp, n=13)
            self.assertEqual(decont.filter(Document(text=bench_text, id="bad")), (False, "contaminacao"))
            self.assertIs(decont.filter(Document(text=SAMPLE_PT_TEXT, id="good")), True)

    def test_end_to_end_tokenize_and_weighted_bin_merge(self) -> None:
        """Pipeline completo local gera tokenizer.json, .ds e train.bin/val.bin/anneal.bin válidos."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_web = root / "splits" / "train" / "web_pt_alta"
            train_esp = root / "splits" / "train" / "especialista_pt"
            val_web = root / "splits" / "val" / "web_pt_alta"
            ds_train_web = root / "ds" / "train" / "web_pt_alta"
            ds_train_esp = root / "ds" / "train" / "especialista_pt"
            ds_val_web = root / "ds" / "val" / "web_pt_alta"
            out_root = root / "final_out"
            scratch = root / "scratch"

            # 1) Gera documentos sintéticos nas fatias
            def write_docs(folder: Path, prefix: str, n: int) -> None:
                docs = [
                    Document(text=f"{prefix} #{i}: {SAMPLE_PT_TEXT}", id=f"{prefix}_{i}")
                    for i in range(n)
                ]
                LocalPipelineExecutor(
                    pipeline=[docs, JsonlWriter(str(folder), compression="gzip")],
                    tasks=1,
                    workers=1,
                    logging_dir=str(root / "logs" / f"gen_{prefix}"),
                ).run()

            write_docs(train_web, "web_train", 30)
            write_docs(train_esp, "esp_train", 20)
            write_docs(val_web, "web_val", 10)

            # 2) Treina tokenizer BPE (<pad>, <unk>, <eos>) diretamente em out_root + fertilidade
            reports_dir = out_root / "pipeline" / "relatorios"
            tok_path = train_bpe_tokenizer(
                slice_folders={"web_pt_alta": str(train_web), "especialista_pt": str(train_esp)},
                slice_weights={"web_pt_alta": 0.6, "especialista_pt": 0.4},
                output_folder=str(out_root),
                reports_folder=str(reports_dir),
                vocab_size=512,
                total_docs=50,
                eos_token="<eos>",
            )
            self.assertTrue((out_root / "tokenizer.json").exists())
            self.assertTrue((reports_dir / "tokenizer_info.json").exists())

            # 3) Tokeniza cada fatia com GCSDocumentTokenizer
            for name, src, dst in [
                ("tw", train_web, ds_train_web),
                ("te", train_esp, ds_train_esp),
                ("vw", val_web, ds_val_web),
            ]:
                LocalPipelineExecutor(
                    pipeline=[
                        JsonlReader(str(src)),
                        GCSDocumentTokenizer(
                            output_folder=str(dst),
                            tokenizer_uri=tok_path,
                            local_working_dir=str(scratch / f"tok_{name}"),
                            save_filename=name,
                            eos_token="<eos>",
                            shuffle_documents=True,
                            seed=42,
                        ),
                    ],
                    tasks=1,
                    workers=1,
                    logging_dir=str(root / "logs" / f"tok_{name}"),
                ).run()

            # 4) Gera train.bin, val.bin, anneal.bin e *_meta.json com WeightedBinMerger
            for fname, folders, weights, target in [
                (
                    "train.bin",
                    {"web_pt_alta": str(ds_train_web), "especialista_pt": str(ds_train_esp)},
                    {"web_pt_alta": 0.6, "especialista_pt": 0.4},
                    4000,
                ),
                (
                    "val.bin",
                    {"web_pt_alta": str(ds_val_web)},
                    {"web_pt_alta": 1.0},
                    500,
                ),
                (
                    "anneal.bin",
                    {"web_pt_alta": str(ds_train_web), "especialista_pt": str(ds_train_esp)},
                    {"web_pt_alta": 0.2, "especialista_pt": 0.8},
                    1000,
                ),
            ]:
                merger = WeightedBinMerger(
                    slice_folders=folders,
                    weights=weights,
                    max_epochs={"web_pt_alta": 4, "especialista_pt": 4},
                    target_tokens=target,
                    output_folder=str(out_root),
                    output_filename=fname,
                    local_working_dir=str(scratch),
                    tokenizer_uri=tok_path,
                    token_size=2,
                    chunk_tokens=128,
                    seed=42,
                )
                merger.run(rank=0, world_size=1)

                bin_file = out_root / fname
                stem = fname.removesuffix(".bin")
                meta_file = out_root / f"{stem}_meta.json"
                manifest_file = out_root / f"{fname}.manifest.json"
                self.assertTrue(bin_file.exists())
                self.assertTrue(meta_file.exists())
                self.assertTrue(manifest_file.exists())

                stats = verify_bin_file(bin_file, vocab_size=512)
                self.assertEqual(stats["total_tokens"], target)
                self.assertGreaterEqual(stats["min_id"], 0)
                self.assertLess(stats["max_id"], 512)

                sp_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                self.assertEqual(sp_meta["tokens"], target)
                self.assertEqual(len(sp_meta["sha256"]), 64)
                self.assertEqual(len(sp_meta["tokenizer_sha"]), 64)

                # Confere leitura direta via np.memmap igual ao notebook de treino
                arr = np.memmap(bin_file, dtype=np.uint16, mode="r")
                self.assertEqual(len(arr), target)
                del arr

            # 5) Gera DATASHEET.md, data_manifest.json, estatisticas.json e treino_snippet.txt (Seções 17-20)
            settings = PipelineSettings(
                bucket_uri=str(root),
                run_name="final_out",
                mode="demo",
                executor_mode="local",
            )
            manifest = generate_datasheet_and_manifest(settings, resolve_hf_revisions=False)
            self.assertEqual(manifest["dataset"], "pipeline_mix_1b")
            self.assertEqual(manifest["train_tokens"], 4000)
            self.assertEqual(manifest["val_tokens"], 500)
            self.assertTrue((out_root / "DATASHEET.md").exists())
            self.assertTrue((out_root / "data_manifest.json").exists())
            self.assertTrue((out_root / "treino_snippet.txt").exists())
            self.assertTrue((reports_dir / "estatisticas.json").exists())

            datasheet_text = (out_root / "DATASHEET.md").read_text(encoding="utf-8")
            self.assertIn("# Datasheet · final_out", datasheet_text)
            self.assertIn("## Fontes", datasheet_text)
            self.assertIn("## O que cada etapa removeu", datasheet_text)
            self.assertIn("## Dados pessoais trocados por valores fictícios", datasheet_text)
            self.assertIn("## Descontaminação (13-gramas)", datasheet_text)
            self.assertIn("## Mistura de treino", datasheet_text)
            self.assertIn("## Tokenizer", datasheet_text)


if __name__ == "__main__":
    unittest.main()
