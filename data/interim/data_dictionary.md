# Dicionário de Dados e Relatório de Preparação — Etapa 1

## 1. Fonte de Dados e Justificativa Metodológica
Os dados de entrada provêm do benchmark público **HaluEval** (Li et al., *EMNLP 2023*, licença MIT), composto por **34.507 registros** distribuídos em quatro arquivos (`qa_data.json`, `dialogue_data.json`, `summarization_data.json` e `general_data.json`).

### Por que `qa_data.json` foi escolhido como base principal?
1. **Gabarito factual objetivo (`right_answer`):** Permite avaliar se a resposta gerada via API na Etapa 2 está certa ou errada com baixa ambiguidade (mediana de 2 palavras por resposta).
2. **Contexto recuperado (`knowledge`):** Simula um cenário corporativo de RAG (Retrieval-Augmented Generation), permitindo testar cenários com e sem contexto.
3. **Variedade de perguntas:** Possibilita segmentar falhas de calibração em 5 tipos de tarefa (verificação binária, comparação, temporal/numérica, entidade/local e fato geral).

## 2. Avaliação ROCCC do Dataset

| Critério | Avaliação |
|---|---|
| **Reliable (Confiável)** | Dataset acadêmico amplamente citado (EMNLP 2023), construído a partir da Wikipedia/HotpotQA, OpenDialKG, CNN/DailyMail e consultas reais ao ChatGPT, com validação humana em subconjuntos. |
| **Original (Original)** | Benchmark publicado originalmente pelo grupo RUCAIBox (Renmin University of China), com fonte rastreável e código público. |
| **Comprehensive (Abrangente)** | Cobre 34.507 exemplos em 4 tarefas distintas (QA, Diálogo, Sumarização e Consultas Gerais), permitindo segmentação por categoria de pergunta e tamanho de contexto. |
| **Current (Atual)** | Publicado em 2023; adequado para avaliar conhecimento enciclopédico estável e grounding em contexto, embora não cubra eventos posteriores a 2023 nem jargões internos proprietários. |
| **Cited (Citado)** | Licença MIT com citação formal disponível (Li et al., HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models, EMNLP 2023). |

## 3. Resumo da Auditoria Bruta e Limpeza (`qa_data.json`)

- **Total auditado nos 4 arquivos brutos:** 34.507 registros.
- **Registros lidos em `qa_data.json`:** 10.000
- **Registros removidos (vazios / duplicados / gabarito ambíguo):** 0 / 0 / 0
- **Registros válidos após integridade:** 10.000
- **Registros com correção de encoding (`ftfy` + `NFKC`):** 131
- **Registros com separação de sentenças concatenadas em `knowledge`:** 7.110
- **Registros com normalização de espaços:** 4.026
- **Tamanho da amostra estratificada exportada:** 500 registros (10 marcados como piloto).

## 4. Schema da Amostra (`halueval_sample.parquet` / `.csv`)

| Coluna | Tipo | Descrição | Exemplo |
|---|---|---|---|
| `sample_id` | `string` | Identificador único rastreável ao índice bruto (`QA-XXXXX`). | `QA-00018` |
| `raw_index` | `int64` | Índice da linha original (0-based) em `HaluEval/qa_data.json`. | `18` |
| `question` | `string` | Pergunta factual limpa enviada aos modelos na Etapa 2. | `Dua Lipa, an English singer, songwriter and model, the album` |
| `knowledge` | `string` | Texto de contexto (trechos enciclopédicos) com sentenças reparadas. | `Her self-titled debut studio album was released on 2 June 20...` |
| `right_answer` | `string` | Resposta de referência (gabarito oficial do HaluEval). | `2017` |
| `hallucinated_answer` | `string` | Exemplo de resposta alucinada fornecida pelo HaluEval (referência). | `The album was released in 2018.` |
| `question_category` | `string` | Categoria analítica da pergunta (5 classes). | `temporal_numerica` |
| `question_word_count` | `int64` | Contagem de palavras da pergunta limpa. | `34` |
| `knowledge_word_count` | `int64` | Contagem de palavras do contexto `knowledge`. | `27` |
| `answer_word_count` | `int64` | Contagem de palavras de `right_answer`. | `1` |
| `knowledge_sentence_count` | `int64` | Número estimado de sentenças em `knowledge`. | `1` |
| `has_numeric_answer` | `bool` | Indica se o gabarito contém dígitos numéricos/datas. | `True` |
| `context_length_tier` | `string` | Faixa de extensão do contexto baseada em tercis (`curto`, `medio`, `longo`). | `curto` |
| `was_cleaned_encoding` | `bool` | Flag indicando se houve correção de encoding via `ftfy`. | `False` |
| `was_cleaned_sentence_concat` | `bool` | Flag indicando separação de sentenças concatenadas em `knowledge`. | `False` |
| `was_cleaned_whitespace` | `bool` | Flag indicando normalização de espaços extras. | `True` |
| `was_any_cleaned` | `bool` | Flag indicando se o registro sofreu qualquer limpeza. | `True` |
| `is_pilot` | `bool` | Indica se o registro compõe a subamostra piloto de validação de APIs. | `False` |
