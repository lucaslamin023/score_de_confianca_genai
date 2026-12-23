"""Pipeline da Etapa 1: auditoria do dataset HaluEval, limpeza e amostragem estratificada."""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ftfy
import numpy as np
import pandas as pd

# Padrões compilados para auditoria e limpeza textual
MOJIBAKE_RE = re.compile(r"\u00e2\u20ac|\u00c3[\x80-\xbf]|\u00c2")
SENTENCE_CONCAT_RE = re.compile(
    r"(?:(?<=[a-z]{2})|(?<=\d{2})|(?<=[\)\"\']))[\.?!](?=[A-Z][a-z]|A\s|I\s)"
)
SENTENCE_END_RE = re.compile(r"[\.?!](?:\s|$)")

HALUEVAL_FILES = [
    "qa_data.json",
    "dialogue_data.json",
    "summarization_data.json",
    "general_data.json",
]

CONTEXT_FIELDS = ("knowledge", "dialogue_history", "document")

QUESTION_CATEGORIES = [
    "verificacao_binaria",
    "comparacao_escolha",
    "temporal_numerica",
    "entidade_pessoa_local",
    "fato_conceito_geral",
]

ROCCC_ASSESSMENT = {
    "Reliable (Confiável)": (
        "Dataset acadêmico amplamente citado (EMNLP 2023), construído a partir da Wikipedia/HotpotQA, "
        "OpenDialKG, CNN/DailyMail e consultas reais ao ChatGPT, com validação humana em subconjuntos."
    ),
    "Original (Original)": (
        "Benchmark publicado originalmente pelo grupo RUCAIBox (Renmin University of China), "
        "com fonte rastreável e código público."
    ),
    "Comprehensive (Abrangente)": (
        "Cobre 34.507 exemplos em 4 tarefas distintas (QA, Diálogo, Sumarização e Consultas Gerais), "
        "permitindo segmentação por categoria de pergunta e tamanho de contexto."
    ),
    "Current (Atual)": (
        "Publicado em 2023; adequado para avaliar conhecimento enciclopédico estável e grounding em contexto, "
        "embora não cubra eventos posteriores a 2023 nem jargões internos proprietários."
    ),
    "Cited (Citado)": (
        "Licença MIT com citação formal disponível (Li et al., HaluEval: A Large-Scale Hallucination "
        "Evaluation Benchmark for Large Language Models, EMNLP 2023)."
    ),
}


def _extract_snippet(text: str, pos: int, radius: int = 35) -> str:
    """Retorna um trecho curto em torno de uma posição para logs de antes/depois."""
    start = max(0, pos - radius)
    end = min(len(text), pos + radius)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{text[start:end]}{suffix}"


def audit_raw_halueval(halueval_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audita os quatro arquivos JSONL brutos em HaluEval/ sem modificá-los."""
    inventory_rows: list[dict[str, Any]] = []
    detailed_files: dict[str, Any] = {}

    for filename in HALUEVAL_FILES:
        file_path = halueval_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Arquivo esperado não encontrado: {file_path}")

        size_mb = round(file_path.stat().st_size / (1024 * 1024), 2)
        rows: list[dict[str, Any]] = []
        with file_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))

        columns = list(rows[0].keys()) if rows else []
        empty_by_col: dict[str, int] = {col: 0 for col in columns}
        lead_trail_ws = 0
        multi_space = 0
        mojibake_rows = 0
        concat_sentences = 0

        for row in rows:
            row_has_mojibake = False
            for col in columns:
                val = row.get(col)
                if isinstance(val, str):
                    if not val.strip():
                        empty_by_col[col] += 1
                    if val != val.strip():
                        lead_trail_ws += 1
                    if "  " in val:
                        multi_space += 1
                    if MOJIBAKE_RE.search(val):
                        row_has_mojibake = True
                    if col in CONTEXT_FIELDS and SENTENCE_CONCAT_RE.search(val):
                        concat_sentences += 1
                elif val is None:
                    empty_by_col[col] += 1
            if row_has_mojibake:
                mojibake_rows += 1

        empty_total = sum(empty_by_col.values())
        extra_info: dict[str, Any] = {}
        if filename == "general_data.json":
            label_counts = dict(Counter(str(r.get("hallucination", "")) for r in rows))
            dup_ids = len(rows) - len({r.get("ID") for r in rows})
            total_n = len(rows)
            yes_n = label_counts.get("yes", 0)
            extra_info = {
                "distribuicao_hallucination": label_counts,
                "taxa_alucinacao_pct": round(100.0 * yes_n / total_n, 2) if total_n else 0.0,
                "ids_duplicados": dup_ids,
            }

        inventory_rows.append(
            {
                "arquivo": filename,
                "tamanho_mb": size_mb,
                "total_registros": len(rows),
                "colunas": ", ".join(columns),
                "campos_vazios_total": empty_total,
                "espacos_inicio_fim": lead_trail_ws,
                "espacos_multiplos": multi_space,
                "mojibake_detectado": mojibake_rows,
                "sentencas_concatenadas": concat_sentences,
            }
        )

        detailed_files[filename] = {
            "tamanho_mb": size_mb,
            "total_registros": len(rows),
            "colunas": columns,
            "campos_vazios_total": empty_total,
            "campos_vazios_por_coluna": empty_by_col,
            "espacos_inicio_fim": lead_trail_ws,
            "espacos_multiplos": multi_space,
            "mojibake_detectado": mojibake_rows,
            "sentencas_concatenadas": concat_sentences,
            **extra_info,
        }

    inventory_df = pd.DataFrame(inventory_rows)
    return inventory_df, detailed_files


def clean_text(text: str, fix_sentence_concat: bool = False) -> tuple[str, dict[str, bool]]:
    """Normaliza encoding UTF-8/Unicode, repara sentenças concatenadas (opcional) e limpa espaços."""
    fixed_enc = ftfy.fix_text(text)
    norm = unicodedata.normalize("NFKC", fixed_enc)
    was_cleaned_encoding = fixed_enc != text

    if fix_sentence_concat:
        after_concat = SENTENCE_CONCAT_RE.sub(r"\g<0> ", norm)
        was_cleaned_sentence_concat = after_concat != norm
    else:
        after_concat = norm
        was_cleaned_sentence_concat = False

    stripped = after_concat.strip()
    cleaned = re.sub(r"[ \t]{2,}", " ", stripped)
    was_cleaned_whitespace = cleaned != after_concat

    flags = {
        "was_cleaned_encoding": was_cleaned_encoding,
        "was_cleaned_sentence_concat": was_cleaned_sentence_concat,
        "was_cleaned_whitespace": was_cleaned_whitespace,
    }
    return cleaned, flags


def categorize_question(question: str, right_answer: str) -> str:
    """Classifica cada pergunta QA em uma das cinco categorias analíticas."""
    ql = question.strip().lower()
    al = right_answer.strip().lower().rstrip(".")
    first = ql.split()[0].rstrip("?,") if ql.split() else ""
    if al in {"yes", "no"} or first in {
        "are",
        "is",
        "were",
        "was",
        "did",
        "do",
        "does",
        "can",
        "could",
        "has",
        "have",
        "had",
    }:
        return "verificacao_binaria"
    if first == "which" or " or " in ql or any(
        w in ql for w in ["older", "younger", "earlier", "later", "more ", "less ", "first,"]
    ):
        return "comparacao_escolha"
    if (
        first == "when"
        or any(
            ql.startswith(p)
            for p in ["what year", "in what year", "how many", "how much", "how long", "how old"]
        )
        or bool(re.search(r"\b\d+\b", al))
    ):
        return "temporal_numerica"
    if first in {"who", "whom", "whose", "where"} or any(
        p in ql
        for p in [
            "what city",
            "what country",
            "what state",
            "what nationality",
            "born in",
            "headquartered in",
            "located in",
        ]
    ):
        return "entidade_pessoa_local"
    return "fato_conceito_geral"


def clean_qa_dataset(qa_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Limpa qa_data.json, aplica checagens de integridade e cria atributos de segmentação."""
    raw_rows: list[dict[str, Any]] = []
    with qa_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                raw_rows.append(json.loads(line))

    records: list[dict[str, Any]] = []
    examples_by_type: dict[str, list[dict[str, Any]]] = {
        "encoding": [],
        "sentence_concat": [],
        "whitespace": [],
    }

    for raw_idx, row in enumerate(raw_rows):
        q_raw = str(row.get("question", ""))
        k_raw = str(row.get("knowledge", ""))
        ra_raw = str(row.get("right_answer", ""))
        ha_raw = str(row.get("hallucinated_answer", ""))

        q_clean, q_flags = clean_text(q_raw, fix_sentence_concat=False)
        k_clean, k_flags = clean_text(k_raw, fix_sentence_concat=True)
        ra_clean, ra_flags = clean_text(ra_raw, fix_sentence_concat=False)
        ha_clean, ha_flags = clean_text(ha_raw, fix_sentence_concat=False)

        was_enc = any(
            f["was_cleaned_encoding"] for f in (q_flags, k_flags, ra_flags, ha_flags)
        )
        was_concat = k_flags["was_cleaned_sentence_concat"]
        was_ws = any(
            f["was_cleaned_whitespace"] for f in (q_flags, k_flags, ra_flags, ha_flags)
        )
        was_any = was_enc or was_concat or was_ws

        sample_id = f"QA-{raw_idx:05d}"

        # Captura exemplos reais de antes/depois para documentar a limpeza
        if was_enc and len(examples_by_type["encoding"]) < 3:
            for field_name, raw_val, clean_val, fl in (
                ("question", q_raw, q_clean, q_flags),
                ("knowledge", k_raw, k_clean, k_flags),
                ("right_answer", ra_raw, ra_clean, ra_flags),
                ("hallucinated_answer", ha_raw, ha_clean, ha_flags),
            ):
                if fl["was_cleaned_encoding"]:
                    m = MOJIBAKE_RE.search(raw_val)
                    pos = m.start() if m else 0
                    examples_by_type["encoding"].append(
                        {
                            "sample_id": sample_id,
                            "campo": field_name,
                            "tipo_limpeza": "correcao_encoding_ftfy",
                            "antes": _extract_snippet(raw_val, pos),
                            "depois": _extract_snippet(clean_val, pos),
                        }
                    )
                    break

        if was_concat and len(examples_by_type["sentence_concat"]) < 3:
            m = SENTENCE_CONCAT_RE.search(k_raw)
            pos = m.start() if m else 0
            examples_by_type["sentence_concat"].append(
                {
                    "sample_id": sample_id,
                    "campo": "knowledge",
                    "tipo_limpeza": "separacao_sentencas_concatenadas",
                    "antes": _extract_snippet(k_raw, pos),
                    "depois": _extract_snippet(k_clean, pos),
                }
            )

        if was_ws and len(examples_by_type["whitespace"]) < 2:
            for field_name, raw_val, clean_val, fl in (
                ("question", q_raw, q_clean, q_flags),
                ("knowledge", k_raw, k_clean, k_flags),
                ("right_answer", ra_raw, ra_clean, ra_flags),
            ):
                if fl["was_cleaned_whitespace"]:
                    pos = raw_val.find("  ")
                    if pos == -1:
                        pos = len(raw_val) - 1 if raw_val.endswith(" ") else 0
                    examples_by_type["whitespace"].append(
                        {
                            "sample_id": sample_id,
                            "campo": field_name,
                            "tipo_limpeza": "normalizacao_espacos",
                            "antes": repr(_extract_snippet(raw_val, pos)),
                            "depois": repr(_extract_snippet(clean_val, pos)),
                        }
                    )
                    break

        records.append(
            {
                "sample_id": sample_id,
                "raw_index": raw_idx,
                "question": q_clean,
                "knowledge": k_clean,
                "right_answer": ra_clean,
                "hallucinated_answer": ha_clean,
                "was_cleaned_encoding": was_enc,
                "was_cleaned_sentence_concat": was_concat,
                "was_cleaned_whitespace": was_ws,
                "was_any_cleaned": was_any,
            }
        )

    df = pd.DataFrame(records)
    total_inicial = len(df)

    # Checagens de integridade e descarte de anomalias
    required_cols = ["question", "knowledge", "right_answer", "hallucinated_answer"]
    mask_empty = pd.Series(False, index=df.index)
    for col in required_cols:
        mask_empty |= df[col].str.strip().eq("")
    removidos_vazios = int(mask_empty.sum())
    df = df[~mask_empty].copy()

    q_norm = df["question"].str.lower().str.strip()
    mask_dup = q_norm.duplicated(keep="first")
    removidos_duplicados = int(mask_dup.sum())
    df = df[~mask_dup].copy()

    mask_ambiguous = (
        df["right_answer"].str.lower().str.strip()
        == df["hallucinated_answer"].str.lower().str.strip()
    )
    removidos_gabarito_ambiguo = int(mask_ambiguous.sum())
    df = df[~mask_ambiguous].reset_index(drop=True)

    # Atributos analíticos para estratificação e segmentação
    df["question_category"] = [
        categorize_question(q, ra) for q, ra in zip(df["question"], df["right_answer"])
    ]
    df["question_word_count"] = df["question"].str.split().str.len().astype(int)
    df["knowledge_word_count"] = df["knowledge"].str.split().str.len().astype(int)
    df["answer_word_count"] = df["right_answer"].str.split().str.len().astype(int)
    df["knowledge_sentence_count"] = (
        df["knowledge"]
        .apply(lambda s: max(1, len(SENTENCE_END_RE.findall(s))))
        .astype(int)
    )
    df["has_numeric_answer"] = df["right_answer"].str.contains(r"\d", regex=True)
    df["context_length_tier"] = pd.qcut(
        df["knowledge_word_count"], q=3, labels=["curto", "medio", "longo"]
    ).astype(str)

    cleaning_examples = (
        examples_by_type["encoding"]
        + examples_by_type["sentence_concat"]
        + examples_by_type["whitespace"]
    )[:8]

    qa_stats = {
        "total_inicial": total_inicial,
        "total_valido": len(df),
        "removidos_vazios": removidos_vazios,
        "removidos_duplicados": removidos_duplicados,
        "removidos_gabarito_ambiguo": removidos_gabarito_ambiguo,
        "registros_com_encoding_corrigido": int(df["was_cleaned_encoding"].sum()),
        "registros_com_sentencas_separadas": int(df["was_cleaned_sentence_concat"].sum()),
        "registros_com_espacos_normalizados": int(df["was_cleaned_whitespace"].sum()),
        "registros_com_qualquer_limpeza": int(df["was_any_cleaned"].sum()),
        "cleaning_examples": cleaning_examples,
    }
    return df, qa_stats


def _hamilton_allocation(counts: dict[str, int], total_target: int) -> dict[str, int]:
    """Calcula alocação proporcional inteira pelo método dos maiores restos (Hamilton)."""
    non_empty = {k: v for k, v in counts.items() if v > 0}
    if total_target < len(non_empty):
        raise ValueError(
            f"sample_size ({total_target}) menor que o número de estratos não vazios ({len(non_empty)})."
        )

    total_pop = sum(non_empty.values())
    exact_quotas = {k: total_target * (v / total_pop) for k, v in non_empty.items()}
    alloc = {k: max(1, math.floor(q)) for k, q in exact_quotas.items()}

    # Ajuste caso a imposição de mínimo=1 ultrapasse ou falte vagas
    diff = total_target - sum(alloc.values())
    if diff > 0:
        remainders = sorted(
            non_empty.keys(),
            key=lambda k: (-(exact_quotas[k] - math.floor(exact_quotas[k])), k),
        )
        idx = 0
        while diff > 0:
            key = remainders[idx % len(remainders)]
            if alloc[key] < non_empty[key]:
                alloc[key] += 1
                diff -= 1
            idx += 1
    elif diff < 0:
        # Reduz de estratos com maior alocação (>1)
        candidates = sorted(non_empty.keys(), key=lambda k: (-alloc[k], k))
        idx = 0
        while diff < 0:
            key = candidates[idx % len(candidates)]
            if alloc[key] > 1:
                alloc[key] -= 1
                diff += 1
            idx += 1

    return alloc


def stratified_sample_qa(
    df: pd.DataFrame, sample_size: int = 300, pilot_size: int = 10, seed: int = 42
) -> pd.DataFrame:
    """Seleciona amostra estratificada por categoria e faixa de contexto, marcando subamostra piloto."""
    rng = np.random.default_rng(seed)
    working = df.copy()
    working["stratum"] = working["question_category"] + "__" + working["context_length_tier"]

    stratum_counts = working["stratum"].value_counts().to_dict()
    allocations = _hamilton_allocation(stratum_counts, sample_size)

    sampled_indices: list[int] = []
    for stratum in sorted(allocations.keys()):
        n_take = allocations[stratum]
        pool = working.index[working["stratum"] == stratum].to_numpy()
        chosen = rng.choice(pool, size=n_take, replace=False)
        sampled_indices.extend(chosen.tolist())

    sample_df = working.loc[sampled_indices].copy()
    sample_df["is_pilot"] = False

    # Seleção da subamostra piloto balanceada pelas categorias e faixas de contexto
    categories = sorted(sample_df["question_category"].unique())
    per_cat = pilot_size // len(categories)
    remainder = pilot_size % len(categories)
    pilot_indices: list[int] = []

    for cat_idx, cat in enumerate(categories):
        need = per_cat + (1 if cat_idx < remainder else 0)
        cat_pool = sample_df[sample_df["question_category"] == cat]

        # Prefere combinações distintas (ex.: curto e longo) quando possível
        preferred_tiers = ["curto", "longo", "medio"]
        chosen_for_cat: list[int] = []
        for tier in preferred_tiers:
            if len(chosen_for_cat) >= need:
                break
            tier_idxs = cat_pool.index[cat_pool["context_length_tier"] == tier].to_numpy()
            if len(tier_idxs) > 0:
                picked = int(rng.choice(tier_idxs, size=1, replace=False)[0])
                chosen_for_cat.append(picked)

        if len(chosen_for_cat) < need:
            remaining_pool = np.array(
                [idx for idx in cat_pool.index if idx not in chosen_for_cat]
            )
            extra = rng.choice(
                remaining_pool, size=need - len(chosen_for_cat), replace=False
            ).tolist()
            chosen_for_cat.extend(int(x) for x in extra)

        pilot_indices.extend(chosen_for_cat)

    sample_df.loc[pilot_indices, "is_pilot"] = True
    sample_df = (
        sample_df.drop(columns=["stratum"])
        .sort_values("raw_index", ascending=True)
        .reset_index(drop=True)
    )
    return sample_df


def _distribution_comparison(
    pop_df: pd.DataFrame, sample_df: pd.DataFrame, col: str
) -> list[dict[str, Any]]:
    """Compara proporções entre população limpa e amostra estratificada."""
    pop_counts = pop_df[col].value_counts()
    samp_counts = sample_df[col].value_counts()
    rows: list[dict[str, Any]] = []
    for key in sorted(pop_counts.index):
        p_n = int(pop_counts.get(key, 0))
        s_n = int(samp_counts.get(key, 0))
        rows.append(
            {
                "segmento": str(key),
                "populacao_n": p_n,
                "populacao_pct": round(100.0 * p_n / len(pop_df), 2),
                "amostra_n": s_n,
                "amostra_pct": round(100.0 * s_n / len(sample_df), 2),
            }
        )
    return rows


def _build_data_dictionary(
    qa_stats: dict[str, Any], sample_df: pd.DataFrame, inventory_df: pd.DataFrame
) -> str:
    """Gera o dicionário de dados em Markdown (PT-BR) para documentação do estudo."""
    total_raw = int(inventory_df["total_registros"].sum())
    lines = [
        "# Dicionário de Dados e Relatório de Preparação - Etapa 1",
        "",
        "## 1. Fonte de Dados e Justificativa Metodológica",
        (
            "Os dados de entrada provêm do benchmark público **HaluEval** "
            "(Li et al., *EMNLP 2023*, licença MIT), composto por **34.507 registros** "
            "distribuídos em quatro arquivos (`qa_data.json`, `dialogue_data.json`, "
            "`summarization_data.json` e `general_data.json`)."
        ),
        "",
        "### Por que `qa_data.json` foi escolhido como base principal?",
        (
            "1. **Gabarito factual objetivo (`right_answer`):** Permite avaliar se a resposta gerada "
            "via API na Etapa 2 está certa ou errada com baixa ambiguidade (mediana de 2 palavras por resposta)."
        ),
        (
            "2. **Contexto recuperado (`knowledge`):** Simula um cenário corporativo de RAG "
            "(Retrieval-Augmented Generation), permitindo testar cenários com e sem contexto."
        ),
        (
            "3. **Variedade de perguntas:** Possibilita segmentar falhas de calibração em 5 tipos de tarefa "
            "(verificação binária, comparação, temporal/numérica, entidade/local e fato geral)."
        ),
        "",
        "## 2. Avaliação ROCCC do Dataset",
        "",
        "| Critério | Avaliação |",
        "|---|---|",
    ]
    for k, v in ROCCC_ASSESSMENT.items():
        lines.append(f"| **{k}** | {v} |")

    lines.extend(
        [
            "",
            "## 3. Resumo da Auditoria Bruta e Limpeza (`qa_data.json`)",
            "",
            f"- **Total auditado nos 4 arquivos brutos:** {total_raw:,} registros.".replace(",", "."),
            f"- **Registros lidos em `qa_data.json`:** {qa_stats['total_inicial']:,}".replace(",", "."),
            f"- **Registros removidos (vazios / duplicados / gabarito ambíguo):** "
            f"{qa_stats['removidos_vazios']} / {qa_stats['removidos_duplicados']} / {qa_stats['removidos_gabarito_ambiguo']}",
            f"- **Registros válidos após integridade:** {qa_stats['total_valido']:,}".replace(",", "."),
            f"- **Registros com correção de encoding (`ftfy` + `NFKC`):** {qa_stats['registros_com_encoding_corrigido']:,}".replace(",", "."),
            f"- **Registros com separação de sentenças concatenadas em `knowledge`:** {qa_stats['registros_com_sentencas_separadas']:,}".replace(",", "."),
            f"- **Registros com normalização de espaços:** {qa_stats['registros_com_espacos_normalizados']:,}".replace(",", "."),
            f"- **Tamanho da amostra estratificada exportada:** {len(sample_df)} registros ({int(sample_df['is_pilot'].sum())} marcados como piloto).",
            "",
            "## 4. Schema da Amostra (`halueval_sample.parquet` / `.csv`)",
            "",
            "| Coluna | Tipo | Descrição | Exemplo |",
            "|---|---|---|---|",
        ]
    )

    ex = sample_df.iloc[0]
    schema_docs = [
        ("sample_id", "string", "Identificador único rastreável ao índice bruto (`QA-XXXXX`).", str(ex["sample_id"])),
        ("raw_index", "int64", "Índice da linha original (0-based) em `HaluEval/qa_data.json`.", str(ex["raw_index"])),
        ("question", "string", "Pergunta factual limpa enviada aos modelos na Etapa 2.", str(ex["question"])[:60]),
        ("knowledge", "string", "Texto de contexto (trechos enciclopédicos) com sentenças reparadas.", str(ex["knowledge"])[:60] + "..."),
        ("right_answer", "string", "Resposta de referência (gabarito oficial do HaluEval).", str(ex["right_answer"])),
        ("hallucinated_answer", "string", "Exemplo de resposta alucinada fornecida pelo HaluEval (referência).", str(ex["hallucinated_answer"])[:60]),
        ("question_category", "string", "Categoria analítica da pergunta (5 classes).", str(ex["question_category"])),
        ("question_word_count", "int64", "Contagem de palavras da pergunta limpa.", str(ex["question_word_count"])),
        ("knowledge_word_count", "int64", "Contagem de palavras do contexto `knowledge`.", str(ex["knowledge_word_count"])),
        ("answer_word_count", "int64", "Contagem de palavras de `right_answer`.", str(ex["answer_word_count"])),
        ("knowledge_sentence_count", "int64", "Número estimado de sentenças em `knowledge`.", str(ex["knowledge_sentence_count"])),
        ("has_numeric_answer", "bool", "Indica se o gabarito contém dígitos numéricos/datas.", str(bool(ex["has_numeric_answer"]))),
        ("context_length_tier", "string", "Faixa de extensão do contexto baseada em tercis (`curto`, `medio`, `longo`).", str(ex["context_length_tier"])),
        ("was_cleaned_encoding", "bool", "Flag indicando se houve correção de encoding via `ftfy`.", str(bool(ex["was_cleaned_encoding"]))),
        ("was_cleaned_sentence_concat", "bool", "Flag indicando separação de sentenças concatenadas em `knowledge`.", str(bool(ex["was_cleaned_sentence_concat"]))),
        ("was_cleaned_whitespace", "bool", "Flag indicando normalização de espaços extras.", str(bool(ex["was_cleaned_whitespace"]))),
        ("was_any_cleaned", "bool", "Flag indicando se o registro sofreu qualquer limpeza.", str(bool(ex["was_any_cleaned"]))),
        ("is_pilot", "bool", "Indica se o registro compõe a subamostra piloto de validação de APIs.", str(bool(ex["is_pilot"]))),
    ]
    for col_name, dtype, desc, sample_val in schema_docs:
        safe_val = sample_val.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{col_name}` | `{dtype}` | {desc} | `{safe_val}` |")

    return "\n".join(lines) + "\n"


def write_outputs(
    interim_dir: Path,
    inventory_df: pd.DataFrame,
    detailed_files: dict[str, Any],
    clean_full_df: pd.DataFrame,
    qa_stats: dict[str, Any],
    sample_df: pd.DataFrame,
    sample_size: int,
    pilot_size: int,
    seed: int,
) -> None:
    """Exporta todos os artefatos estruturados da Etapa 1 para data/interim/."""
    interim_dir.mkdir(parents=True, exist_ok=True)

    inventory_df.to_csv(interim_dir / "halueval_inventory.csv", index=False, encoding="utf-8")
    clean_full_df.to_parquet(interim_dir / "halueval_qa_clean_full.parquet", index=False)
    sample_df.to_parquet(interim_dir / "halueval_sample.parquet", index=False)
    sample_df.to_csv(interim_dir / "halueval_sample.csv", index=False, encoding="utf-8")

    pilot_df = sample_df[sample_df["is_pilot"]].copy()
    pilot_df.to_csv(interim_dir / "pilot_sample.csv", index=False, encoding="utf-8")

    report = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_file": "HaluEval/qa_data.json",
            "sample_size": sample_size,
            "pilot_size": pilot_size,
            "random_seed": seed,
        },
        "roccc_assessment": ROCCC_ASSESSMENT,
        "raw_inventory": detailed_files,
        "qa_cleaning_summary": {
            k: v for k, v in qa_stats.items() if k != "cleaning_examples"
        },
        "stratification_comparison": {
            "question_category": _distribution_comparison(
                clean_full_df, sample_df, "question_category"
            ),
            "context_length_tier": _distribution_comparison(
                clean_full_df, sample_df, "context_length_tier"
            ),
        },
        "cleaning_examples": qa_stats["cleaning_examples"],
    }
    (interim_dir / "cleaning_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    data_dict_md = _build_data_dictionary(qa_stats, sample_df, inventory_df)
    (interim_dir / "data_dictionary.md").write_text(data_dict_md, encoding="utf-8")


def run_pipeline(
    project_root: Path, sample_size: int = 300, pilot_size: int = 10, seed: int = 42
) -> dict[str, Any]:
    """Orquestra auditoria, limpeza, amostragem estratificada e exportação."""
    halueval_dir = project_root / "HaluEval"
    interim_dir = project_root / "data" / "interim"

    inventory_df, detailed_files = audit_raw_halueval(halueval_dir)
    clean_full_df, qa_stats = clean_qa_dataset(halueval_dir / "qa_data.json")
    sample_df = stratified_sample_qa(
        clean_full_df, sample_size=sample_size, pilot_size=pilot_size, seed=seed
    )
    write_outputs(
        interim_dir=interim_dir,
        inventory_df=inventory_df,
        detailed_files=detailed_files,
        clean_full_df=clean_full_df,
        qa_stats=qa_stats,
        sample_df=sample_df,
        sample_size=sample_size,
        pilot_size=pilot_size,
        seed=seed,
    )

    return {
        "total_raw": int(inventory_df["total_registros"].sum()),
        "qa_valid": len(clean_full_df),
        "qa_stats": qa_stats,
        "sample_size": len(sample_df),
        "pilot_size": int(sample_df["is_pilot"].sum()),
        "interim_dir": interim_dir,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Etapa 1: Auditoria, limpeza e amostragem estratificada do HaluEval."
    )
    parser.add_argument("--sample-size", type=int, default=300, help="Tamanho da amostra principal.")
    parser.add_argument("--pilot-size", type=int, default=10, help="Tamanho da subamostra piloto.")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória para reprodutibilidade.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    summary = run_pipeline(
        project_root=project_root,
        sample_size=args.sample_size,
        pilot_size=args.pilot_size,
        seed=args.seed,
    )

    qa_stats = summary["qa_stats"]
    print("=== Etapa 1 Concluída: Preparação e Limpeza (HaluEval) ===")
    print(f"Total de registros brutos auditados (4 arquivos): {summary['total_raw']}")
    print(f"Registros válidos em qa_data.json: {summary['qa_valid']}")
    print(f"  - Sentenças concatenadas reparadas (knowledge): {qa_stats['registros_com_sentencas_separadas']}")
    print(f"  - Espaços normalizados: {qa_stats['registros_com_espacos_normalizados']}")
    print(f"  - Encoding corrigido (ftfy): {qa_stats['registros_com_encoding_corrigido']}")
    print(f"Amostra estratificada gerada: {summary['sample_size']} registros")
    print(f"Subamostra piloto marcada: {summary['pilot_size']} registros")
    print(f"Arquivos salvos em: {summary['interim_dir']}")


if __name__ == "__main__":
    main()
