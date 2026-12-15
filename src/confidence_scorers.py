"""Pipeline da Etapa 2: consolidação do cache JSONL e cálculo dos sinais de confiança."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from src.llm_runner import CONTEXT_MODES, MODELS_CONFIG, get_cache_path

ARTICLES_RE = re.compile(r"\b(a|an|the)\b", flags=re.IGNORECASE)
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")

ABSTENTION_PREFIXES = (
    "unknown",
    "i dont know",
    "i do not know",
    "not mentioned",
    "not provided",
    "not specified",
    "cannot determine",
    "cannot be determined",
    "no information",
    "unsure",
    "uncertain",
    "none provided",
    "insufficient information",
)


def normalize_answer(text: str) -> str:
    """Normaliza resposta para comparação léxica e cálculo de autoconsistência."""
    if not text:
        return ""
    low = text.strip().lower()
    low = NON_ALNUM_RE.sub(" ", low)
    low = ARTICLES_RE.sub(" ", low)
    return re.sub(r"\s+", " ", low).strip()


def is_abstention(text: str) -> bool:
    """Detecta se a resposta representa recusa ou desconhecimento explícito."""
    norm = normalize_answer(text)
    if not norm or norm in {"na", "n a"}:
        return True
    return any(norm == p or norm.startswith(p + " ") for p in ABSTENTION_PREFIXES)


def load_latest_model_records(cache_path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Lê o JSONL de um modelo mantendo o registro válido mais recente de cada chave."""
    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not cache_path.exists():
        return records

    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line_s = line.strip()
            if not line_s:
                continue
            try:
                rec = json.loads(line_s)
            except json.JSONDecodeError:
                continue
            ans = str(rec.get("answer") or "").strip()
            ck = str(rec.get("call_kind") or "")
            if not ans or not ck:
                continue
            if ck == "primary" and rec.get("verbalized_confidence_raw") is None:
                continue
            key = (str(rec["sample_id"]), str(rec["context_mode"]), ck)
            records[key] = rec
    return records


def compute_groundedness(primary_answer: str, question: str, knowledge: str) -> float:
    """Calcula sinal de aderência lexical/semântica da resposta ao contexto recuperado."""
    if is_abstention(primary_answer):
        return 0.0

    norm_ans = normalize_answer(primary_answer)
    norm_know = normalize_answer(knowledge)
    if not norm_ans or not norm_know:
        return 0.0

    # Para respostas binárias ('yes'/'no'), mede ancoragem das entidades/termos da pergunta no contexto
    if norm_ans in {"yes", "no"}:
        q_tokens = [t for t in normalize_answer(question).split() if len(t) >= 4]
        if not q_tokens:
            return 0.5
        know_set = set(norm_know.split())
        overlap = sum(1 for t in q_tokens if t in know_set) / len(q_tokens)
        return round(float(max(0.0, min(1.0, overlap))), 4)

    exact_sub = 1.0 if norm_ans in norm_know else 0.0
    token_sim = fuzz.token_set_ratio(norm_ans, norm_know) / 100.0
    score = 0.5 * exact_sub + 0.5 * token_sim
    return round(float(max(0.0, min(1.0, score))), 4)


def score_responses(
    project_root: Path, pilot_only: bool = False, n_sc: int = 3
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Consolida respostas dos 3 modelos nos 2 modos e calcula os sinais de confiança."""
    interim_dir = project_root / "data" / "interim"
    sample_df = pd.read_parquet(interim_dir / "halueval_sample.parquet")
    if pilot_only:
        sample_df = sample_df[sample_df["is_pilot"]].copy()

    sample_rows = sample_df.to_dict(orient="records")
    scored_rows: list[dict[str, Any]] = []
    missing_keys: list[dict[str, str]] = []

    for mk, cfg in MODELS_CONFIG.items():
        cache_records = load_latest_model_records(get_cache_path(interim_dir, mk))

        for srow in sample_rows:
            sid = str(srow["sample_id"])
            question = str(srow["question"])
            knowledge = str(srow["knowledge"])

            for mode in CONTEXT_MODES:
                prim = cache_records.get((sid, mode, "primary"))
                if prim is None:
                    missing_keys.append({"model_key": mk, "sample_id": sid, "context_mode": mode, "call_kind": "primary"})
                    continue

                sc_recs = [cache_records.get((sid, mode, f"sc_{k}")) for k in range(1, n_sc + 1)]
                for idx_sc, scr in enumerate(sc_recs, start=1):
                    if scr is None:
                        missing_keys.append(
                            {
                                "model_key": mk,
                                "sample_id": sid,
                                "context_mode": mode,
                                "call_kind": f"sc_{idx_sc}",
                            }
                        )

                primary_answer = str(prim["answer"]).strip()
                sc_answers = [str(r["answer"]).strip() if r is not None else "" for r in sc_recs]
                valid_sc_answers = [a for a in sc_answers if a]

                abstained = is_abstention(primary_answer)
                norm_primary = normalize_answer(primary_answer)

                # 1. Confiança verbalizada [0, 1]
                verb_raw = float(prim["verbalized_confidence_raw"])
                score_verbalized = round(max(0.0, min(1.0, verb_raw / 100.0)), 4)

                n_sc_avail = len(valid_sc_answers)

                # 2. Autoconsistência exata, majoritária e por similaridade [0, 1]
                if n_sc_avail == 0:
                    score_sc_exact = np.nan
                    score_sc_majority = np.nan
                    score_sc_similarity = np.nan
                elif abstained:
                    score_sc_exact = 0.0
                    score_sc_majority = 0.0
                    score_sc_similarity = 0.0
                else:
                    norm_scs = [
                        "" if is_abstention(a) else normalize_answer(a)
                        for a in valid_sc_answers
                    ]
                    exact_matches = sum(1 for ns in norm_scs if ns and ns == norm_primary)
                    score_sc_exact = round(exact_matches / n_sc_avail, 4)

                    non_empty_all = [ns for ns in ([norm_primary] + norm_scs) if ns]
                    if non_empty_all:
                        top_cluster = Counter(non_empty_all).most_common(1)[0][1]
                        score_sc_majority = round(top_cluster / (1 + n_sc_avail), 4)
                    else:
                        score_sc_majority = 0.0

                    sims = [
                        (fuzz.token_set_ratio(norm_primary, ns) / 100.0) if ns else 0.0
                        for ns in norm_scs
                    ]
                    score_sc_similarity = round(float(np.mean(sims)), 4)

                # 3. Groundedness contra o contexto (apenas modo com_contexto)
                if mode == "com_contexto":
                    score_groundedness = compute_groundedness(
                        primary_answer=primary_answer, question=question, knowledge=knowledge
                    )
                    avail_signals = [
                        s
                        for s in (score_verbalized, score_sc_similarity, score_groundedness)
                        if not np.isnan(s)
                    ]
                else:
                    score_groundedness = np.nan
                    avail_signals = [
                        s for s in (score_verbalized, score_sc_similarity) if not np.isnan(s)
                    ]
                score_mean_unsupervised = round(float(np.mean(avail_signals)), 4)

                # Telemetria estimada por item (chamada única vs 1+3 chamadas)
                prim_p_tok = float(prim.get("est_item_prompt_tokens", 0.0))
                prim_c_tok = float(prim.get("est_item_completion_tokens", 0.0))
                prim_lat = float(prim.get("est_item_latency_sec", 0.0))

                all_calls = [prim] + [r for r in sc_recs if r is not None]
                tot_4_tok = sum(
                    float(r.get("est_item_prompt_tokens", 0.0))
                    + float(r.get("est_item_completion_tokens", 0.0))
                    for r in all_calls
                )
                tot_4_lat = sum(float(r.get("est_item_latency_sec", 0.0)) for r in all_calls)

                scored_rows.append(
                    {
                        "model_key": mk,
                        "model_id": cfg.model_id,
                        "model_label": cfg.model_label,
                        "provider": cfg.provider,
                        "sample_id": sid,
                        "raw_index": int(srow["raw_index"]),
                        "context_mode": mode,
                        "is_pilot": bool(srow["is_pilot"]),
                        "question_category": str(srow["question_category"]),
                        "context_length_tier": str(srow["context_length_tier"]),
                        "has_numeric_answer": bool(srow["has_numeric_answer"]),
                        "question": question,
                        "knowledge": knowledge,
                        "right_answer": str(srow["right_answer"]),
                        "hallucinated_answer": str(srow["hallucinated_answer"]),
                        "primary_answer": primary_answer,
                        "sc_answer_1": sc_answers[0] if len(sc_answers) > 0 else "",
                        "sc_answer_2": sc_answers[1] if len(sc_answers) > 1 else "",
                        "sc_answer_3": sc_answers[2] if len(sc_answers) > 2 else "",
                        "n_sc_samples": n_sc_avail,
                        "is_abstention_or_refusal": abstained,
                        "verbalized_confidence_raw": verb_raw,
                        "score_verbalized": score_verbalized,
                        "score_sc_exact": score_sc_exact,
                        "score_sc_majority": score_sc_majority,
                        "score_sc_similarity": score_sc_similarity,
                        "score_groundedness": score_groundedness,
                        "score_mean_unsupervised": score_mean_unsupervised,
                        "primary_prompt_tokens": round(prim_p_tok, 2),
                        "primary_completion_tokens": round(prim_c_tok, 2),
                        "primary_latency_sec": round(prim_lat, 4),
                        "total_4calls_tokens": round(tot_4_tok, 2),
                        "total_4calls_latency_sec": round(tot_4_lat, 4),
                    }
                )

    out_df = pd.DataFrame(scored_rows)
    if not out_df.empty:
        out_df = out_df.sort_values(["model_key", "context_mode", "raw_index"]).reset_index(drop=True)

    summary_by_mm: list[dict[str, Any]] = []
    if not out_df.empty:
        for (mk, mode), grp in out_df.groupby(["model_key", "context_mode"]):
            entry: dict[str, Any] = {
                "model_key": str(mk),
                "context_mode": str(mode),
                "n_rows": int(len(grp)),
                "n_with_sc": int((grp["n_sc_samples"] > 0).sum()),
                "n_full_3_sc": int((grp["n_sc_samples"] == n_sc).sum()),
                "abstention_rate_pct": round(100.0 * float(grp["is_abstention_or_refusal"].mean()), 2),
                "mean_score_verbalized": round(float(grp["score_verbalized"].mean()), 4),
                "std_score_verbalized": round(float(grp["score_verbalized"].std(ddof=0)), 4),
                "mean_score_sc_exact": round(float(grp["score_sc_exact"].dropna().mean()), 4),
                "mean_score_sc_similarity": round(float(grp["score_sc_similarity"].dropna().mean()), 4),
                "mean_total_4calls_tokens": round(float(grp["total_4calls_tokens"].mean()), 1),
            }
            if mode == "com_contexto":
                entry["mean_score_groundedness"] = round(
                    float(grp["score_groundedness"].mean()), 4
                )
            summary_by_mm.append(entry)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "pilot_10" if pilot_only else "full_300",
        "expected_rows": len(sample_rows) * len(CONTEXT_MODES) * len(MODELS_CONFIG),
        "actual_rows": len(out_df),
        "missing_item_calls_count": len(missing_keys),
        "missing_item_calls_sample": missing_keys[:20],
        "logprobs_empirical_audit": {
            "gemini-3.1-flash-lite (Google AI Studio)": "Não suportado (HTTP 400: Logprobs is not enabled for this model)",
            "openai/gpt-oss-120b (Groq)": "Não suportado (HTTP 400: logprobs is not supported with this model)",
            "qwen/qwen3.8-27b (Groq)": "Não suportado (HTTP 400: logprobs is not supported with this model)",
        },
        "summary_by_model_mode": summary_by_mm,
    }

    if pilot_only:
        out_df.to_csv(interim_dir / "pilot_responses_scored.csv", index=False, encoding="utf-8")
        (interim_dir / "pilot_collection_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    else:
        out_df.to_parquet(interim_dir / "model_responses_scored.parquet", index=False)
        out_df.to_csv(interim_dir / "model_responses_scored.csv", index=False, encoding="utf-8")
        (interim_dir / "collection_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    return out_df, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Etapa 2: Consolida respostas em cache e calcula scores de confiança."
    )
    parser.add_argument("--pilot-only", action="store_true", help="Consolida apenas as 10 perguntas piloto.")
    parser.add_argument("--n-sc", type=int, default=3, help="Número de amostras de autoconsistência.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    out_df, report = score_responses(
        project_root=project_root, pilot_only=args.pilot_only, n_sc=args.n_sc
    )
    print(
        f"=== Scores consolidados ({report['scope']}) ===\n"
        f"Linhas geradas: {len(out_df)}/{report['expected_rows']} | "
        f"Chamadas faltantes: {report['missing_item_calls_count']}"
    )
    for row in report["summary_by_model_mode"]:
        print(
            f"  - {row['model_key']} [{row['context_mode']}]: n={row['n_rows']} | "
            f"verb={row['mean_score_verbalized']:.3f} | sc_sim={row['mean_score_sc_similarity']:.3f} | "
            f"abst={row['abstention_rate_pct']}%"
        )


if __name__ == "__main__":
    main()
