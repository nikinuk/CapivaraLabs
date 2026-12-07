# Datasheet · demo_20m_gcp_v1

Gerado em 2026-12-04 07:01 pelo pipeline DataTrove em GKE + KubeRay (modo `demo`).

## Fontes

- **wikipedia_pt** (ref_pt) · wikimedia/wikipedia 20231101.pt · licença: CC BY-SA 4.0 e GFDL · revisão `b04c8d1ceb` · ok
- **fineweb2_pt** (web_pt) · HuggingFaceFW/fineweb-2 por_Latn · licença: ODC-BY 1.0 + termos do Common Crawl · revisão `af9c13333e` · ok
- **LegalPT_dedup** (especialista_pt) · eduagarcia/LegalPT_dedup all · licença: defina_licenca · revisão `faf40c878d` · ok
- **RepoJus** (especialista_pt) · andrebadini/repojus default · licença: CC BY 4.0 · revisão `843022d01a` · ok
- **Jurisprudencias_Br** (especialista_pt) · celsowm/jurisprudencias_br default · licença: defina_licenca · revisão `f54b9659c2` · ok
- **STJ_Decisoes** (local) · txt  · licença: defina_licenca · revisão `-` · ok
- **STJ_Acordaos** (local) · txt  · licença: defina_licenca · revisão `-` · ok

## O que cada etapa removeu

- **wikipedia_pt** · lidos 5,000, aceitos 4,818 · too_short_chars 83, idioma 23, duplicated_5_n_grams 14, top_3_gram 13, top_4_gram 13, dup_line_frac 12
- **fineweb2_pt** · lidos 20,000, aceitos 17,168 · too_few_sentences 1,427, char_dup_ratio 912, line_punct_ratio 210, short_line_ratio 144, curly_bracket 54, duplicated_5_n_grams 20
- **LegalPT_dedup** · lidos 5,000, aceitos 2,427 · gopher_below_alpha_threshold 2,030, too_short_chars 237, duplicated_5_n_grams 106, dup_line_frac 70, top_4_gram 23, too_long_chars 18
- **RepoJus** · lidos 5,000, aceitos 475 · gopher_below_alpha_threshold 2,424, duplicated_5_n_grams 1,996, dup_line_frac 60, dup_para_frac 15, duplicated_6_n_grams 9, duplicated_8_n_grams 7
- **Jurisprudencias_Br** · lidos 5,000, aceitos 1,756 · gopher_below_alpha_threshold 2,844, gopher_enough_stop_words 220, too_short_chars 79, duplicated_5_n_grams 41, gopher_short_doc 30, top_4_gram 11
- **STJ_Decisoes** · lidos 608, aceitos 200 · gopher_below_alpha_threshold 375, duplicated_5_n_grams 32, duplicated_10_n_grams 1
- **STJ_Acordaos** · lidos 24, aceitos 2 · duplicated_5_n_grams 21, duplicated_6_n_grams 1

### Deduplicação MinHash LSH (entre fontes)

- **juridico** · lidos 4,860, mantidos 4,659, duplicatas 201

## Dados pessoais trocados por valores fictícios

{'email': 703, 'telefone': 285, 'cnpj': 23, 'ip': 165}

Nomes de pessoas não foram tratados.

## Descontaminação (13-gramas)

- eduagarcia/enem_challenge: ok, 1432 questões
- portuguese-benchmark-datasets/BLUEX: ok, 1422 questões
- eduagarcia/oab_exams: ok, 2210 questões
- Total de documentos removidos por contaminação: 91

## Mistura de treino

Total: 20,000,000 tokens; validação: 200,000.

- web_pt_alta: 55.0% dos tokens (11,000,000), 0.84 épocas
- especialista_pt: 30.0% dos tokens (6,000,000), 1.08 épocas
- ref_pt: 10.0% dos tokens (2,000,000), 0.25 épocas
- local: 5.0% dos tokens (1,000,000), 2.35 épocas

## Mistura de annealing

Total: 2,000,000 tokens.

- especialista_pt: 80.0% dos tokens (1,600,000), 0.29 épocas
- web_pt_alta: 10.0% dos tokens (200,000), 0.02 épocas
- local: 10.0% dos tokens (200,000), 0.47 épocas

## Tokenizer

BPE ByteLevel, 32,000 tokens, sha `9150e565e2e3edb7`. Tokens por palavra: {'web_pt_alta': 1.38, 'ref_pt': 1.4, 'especialista_pt': 1.56, 'local': 1.38}.

## Limites conhecidos

- A identificação de idioma (GlotLID) não separa português brasileiro de europeu.
- Os filtros heurísticos (Gopher/C4/FineWeb) removem parte do texto informal e de listas.
- Nomes próprios de pessoas não são mascarados pelo filtro de PII.
