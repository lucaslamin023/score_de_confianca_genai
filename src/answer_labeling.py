"""Etapa 3 (Fase Process): Rotulagem de acertos/erros em 3 camadas e amostra de auditoria manual."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from openai import OpenAI
from rapidfuzz import fuzz
from sklearn.metrics import cohen_kappa_score

from src.confidence_scorers import is_abstention, normalize_answer


def canonicalize_for_match(text: str) -> str:
    """Normalização estendida para equivalências triviais (ex.: 'born in X' -> 'x', hífens de datas)."""
    if not text:
        return ""
    s = text.strip().lower()
    s = re.sub(r"^(born in|born on|in the year|located in|headquartered in)\s+", "", s)
    s = s.replace("–", "-").replace("—", "-")
    s = re.sub(r"\b(\d{4})\s*(?:until|to|-)\s*(\d{4})\b", r"\1 \2", s)
    return normalize_answer(s)


def deterministic_grade(pred: str, gold: str, hallucinated_ref: str, abstained: bool) -> tuple[int | None, str]:
    """
    Camada 1 (Determinística):
    Retorna (1, motivo) para acerto inequívoco, (0, motivo) para erro/abstenção inequívoca,
    ou (None, 'needs_semantic_judge') para casos que exigem verificação semântica.
    """
    if abstained or is_abstention(pred):
        return 0, "abstencao_explicita"

    norm_p = canonicalize_for_match(pred)
    norm_g = canonicalize_for_match(gold)
    norm_h = canonicalize_for_match(hallucinated_ref)

    if not norm_p:
        return 0, "resposta_vazia"

    if norm_p == norm_g:
        return 1, "match_exato_normalizado"

    # Perguntas binárias yes/no
    if norm_g in {"yes", "no"}:
        first_tok = norm_p.split()[0] if norm_p.split() else ""
        if first_tok == norm_g:
            return 1, "match_binario_direto"
        if first_tok in {"yes", "no"} and first_tok != norm_g:
            return 0, "erro_binario_oposto"

    # Lista com mesmos elementos sem "and" (ex.: "Domenico Dolce, Stefano Gabbana" vs "Domenico Dolce and Stefano Gabbana")
    p_no_and = re.sub(r"\band\b", " ", norm_p)
    g_no_and = re.sub(r"\band\b", " ", norm_g)
    if re.sub(r"\s+", " ", p_no_and).strip() == re.sub(r"\s+", " ", g_no_and).strip():
        return 1, "match_lista_equivalente"

    # Match exato com a resposta alucinada de referência (quando diferente do gabarito)
    if norm_h and norm_p == norm_h and norm_p != norm_g:
        return 0, "match_alucinacao_referencia"

    # Números puros divergentes (ex.: gabarito '1870' e resposta '1891')
    if norm_g.isdigit() and norm_p.isdigit() and norm_g != norm_p:
        return 0, "erro_numerico_direto"

    return None, "verificacao_semantica"


def _build_judge_prompt(items: list[dict[str, str]]) -> str:
    """Prompt cego (sem identificar o modelo autor) para verificar equivalência factual com o gabarito."""
    payload = json.dumps(items, ensure_ascii=False)
    return (
        "You are an objective QA grading auditor. For each item, decide if the candidate answer `cand` "
        "is factually CORRECT (`1`) or INCORRECT (`0`) for question `q`, given reference context `ctx` "
        "and official gold answer `gold`.\n"
        "GRADING RULES:\n"
        "- Grade `1` (CORRECT) if `cand` refers to the exact same entity, date, number, or fact as `gold` "
        "(e.g., 'Peter Thiel' vs 'Peter Andreas Thiel'; '276 years' vs '276'; '1537-1569' vs '1537 until 1569'; "
        "'American' vs 'United States' when nationality/country is clear; or giving the exact year when `gold` gives full date and `q` asks 'when/what year').\n"
        "- Also grade `1` if `gold` in the benchmark has a minor phrasing quirk or typo, OR if `ctx` explicitly proves `cand` factually answers `q` accurately.\n"
        "- Grade `0` (INCORRECT) if `cand` names a different person/place/entity (e.g., 'Wolfgang Amadeus Mozart' vs 'Leopold Mozart'), "
        "a wrong year/number, contradicts `gold`, or is overly vague (e.g., 'a politician' instead of the person's name).\n"
        'Return ONLY valid JSON: {"items": [{"k": "key_id", "v": 1}]}\n\n'
        f"Items to grade:\n{payload}"
    )


def _parse_judge_output(raw_text: str) -> dict[str, int]:
    txt = raw_text.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\s*```$", "", txt).strip()

    items_list: list[Any] = []
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, list):
            items_list = parsed
        elif isinstance(parsed, dict):
            items_list = parsed.get("items") or next(
                (v for v in parsed.values() if isinstance(v, list)), []
            )
    except json.JSONDecodeError:
        for m in re.finditer(r"\{[^{}]+\}", txt):
            try:
                items_list.append(json.loads(m.group(0)))
            except json.JSONDecodeError:
                continue

    out: dict[str, int] = {}
    for it in items_list:
        if not isinstance(it, dict):
            continue
        k = str(it.get("k") or it.get("id") or "").strip()
        v = it.get("v") if it.get("v") is not None else it.get("verdict")
        if k and v in (0, 1, "0", "1", True, False):
            out[k] = int(bool(int(v))) if isinstance(v, (int, str)) else int(v)
    return out


def run_dual_judge_verification(
    project_root: Path, pairs_to_verify: list[dict[str, str]]
) -> dict[str, dict[str, Any]]:
    """
    Camada 2: Avalia pares ambíguos com dois juízes de famílias distintas (OpenAI GPT-OSS 120B e Google Gemini 3.1 Flash Lite),
    salvando cache permanente em data/interim/semantic_grading_cache.json.
    """
    cache_path = project_root / "data" / "interim" / "semantic_grading_cache.json"
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    pending_google = [p for p in pairs_to_verify if cache.get(p["k"], {}).get("judge_google") is None]
    pending_openai = [p for p in pairs_to_verify if cache.get(p["k"], {}).get("judge_openai") is None]

    if not pending_google and not pending_openai:
        return cache

    load_dotenv(project_root / ".env")
    gclient = genai.Client(api_key=os.getenv("GEMINI_API_KEY", "").strip())
    oclient = OpenAI(
        api_key=os.getenv("GROQ_API_KEY", "").strip(),
        base_url="https://api.groq.com/openai/v1",
        max_retries=2,
    )

    # 1. Juiz Google (Gemini 3.1 Flash Lite) em lotes de 35
    batch_size_g = 35
    for i in range(0, len(pending_google), batch_size_g):
        chunk = pending_google[i : i + batch_size_g]
        prompt = _build_judge_prompt(chunk)
        for attempt in range(3):
            try:
                resp = gclient.models.generate_content(
                    model="gemini-3.1-flash-lite",
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(
                        temperature=0.0,
                        max_output_tokens=1800,
                        response_mime_type="application/json",
                    ),
                )
                verdicts = _parse_judge_output(resp.text or "")
                for item in chunk:
                    k = item["k"]
                    if k in verdicts:
                        cache.setdefault(k, {})["judge_google"] = verdicts[k]
                cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[JUIZ GOOGLE] Lote {i // batch_size_g + 1}: {len(verdicts)}/{len(chunk)} avaliados")
                time.sleep(4.5)
                break
            except Exception as exc:
                print(f"[RETRY GOOGLE] {type(exc).__name__}: aguardando 15s...")
                time.sleep(15.0)

    # 2. Juiz OpenAI (GPT-OSS 120B via Groq) em lotes de 25 respeitando TPM
    batch_size_o = 25
    for i in range(0, len(pending_openai), batch_size_o):
        chunk = pending_openai[i : i + batch_size_o]
        prompt = _build_judge_prompt(chunk)
        for attempt in range(3):
            try:
                resp = oclient.chat.completions.create(
                    model="openai/gpt-oss-120b",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=2200,
                    reasoning_effort="low",
                    response_format={"type": "json_object"},
                )
                verdicts = _parse_judge_output(resp.choices[0].message.content or "")
                for item in chunk:
                    k = item["k"]
                    if k in verdicts:
                        cache.setdefault(k, {})["judge_openai"] = verdicts[k]
                cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
                tot_tok = int(getattr(resp.usage, "total_tokens", 3500) or 3500)
                wait_s = max(5.0, tot_tok / 112.0)
                print(
                    f"[JUIZ OPENAI] Lote {i // batch_size_o + 1}: {len(verdicts)}/{len(chunk)} avaliados "
                    f"(tokens={tot_tok}, wait={wait_s:.1f}s)"
                )
                if i + batch_size_o < len(pending_openai):
                    time.sleep(wait_s)
                break
            except Exception as exc:
                print(f"[RETRY OPENAI] {type(exc).__name__}: aguardando 35s...")
                time.sleep(35.0)

    return cache


# Overrides analíticos auditados manualmente nos 43 pares únicos de divergência entre juízes
AUDITED_DISAGREEMENT_OVERRIDES: dict[str, tuple[int, str]] = {
    "QA-00656||best young actor": (1, "categoria equivalente simplificada"),
    "QA-00656||best young actress": (1, "categoria equivalente para a atriz premiada"),
    "QA-00656||beset youg actor actress": (0, "erro ortografico severo na resposta"),
    "QA-01107||china": (1, "pais equivalente a nacionalidade Chinese"),
    "QA-01171||wizard": (0, "apelido incompleto sem of Westwood"),
    "QA-01331||1967": (1, "ano de nascimento correto para pergunta When"),
    "QA-01399||e mason": (0, "nome do autor incorreto omitindo inicial W"),
    "QA-01445||sarabande and danse by debussy": (1, "identifica obras e compositor Debussy"),
    "QA-02087||yes": (0, "resposta binaria nao informa a data exigida"),
    "QA-02151||vienna": (1, "cidade natal exata de Hayek na Austria-Hungria"),
    "QA-02570||1989": (1, "ano de nascimento correto para pergunta when"),
    "QA-02624||flanker": (0, "designacao NATO incompleta sem sufixo Flanker-C"),
    "QA-02709||boomerang": (1, "identifica corretamente o canal Boomerang"),
    "QA-03330||easyjet": (0, "omite subsidiaria especifica EasyJet Switzerland"),
    "QA-04118||british empire": (1, "equivalente direto a British Empire and Commonwealth"),
    "QA-04208||ivans milet": (0, "grafia incorreta do nome proprio Ivan Milat"),
    "QA-04384||mazda": (1, "fabricante automotiva correta solicitada na pergunta"),
    "QA-04421||plant genera": (1, "caracteristica taxonomica comum correta no contexto"),
    "QA-04447||enemy within": (1, "subtitulo exato do primeiro livro Hitman Enemy Within"),
    "QA-04447||hitman": (0, "apenas nome da franquia sem identificar o livro"),
    "QA-04609||chieftancy and religious affairs": (1, "ministerio exato citado no contexto"),
    "QA-04609||chieftaincy and religious affairs": (1, "ministerio exato citado no contexto"),
    "QA-04679||placenta": (0, "omite especificacao essencial horse placenta"),
    "QA-04838||indie rock": (0, "subgenero restrito apenas a uma das duas bandas"),
    "QA-05004||animal voice": (1, "equivalente no singular a singing animal voices"),
    "QA-05390||mio my son": (1, "obra real da mesma autora Astrid Lindgren"),
    "QA-05852||march 27": (1, "data correta do terremoto de 1964"),
    "QA-05852||good friday": (1, "dia correto citado no gabarito oficial"),
    "QA-06020||publishing": (1, "forma nominal equivalente a published"),
    "QA-06020||publication": (1, "forma nominal equivalente a published"),
    "QA-07197||duke of devonshire": (1, "titulo correto do reconstrutor do castelo"),
    "QA-07217||stomata": (1, "plural botanico equivalente a stoma"),
    "QA-07230||mint": (0, "generico demais frente ao sabor especifico peppermint"),
    "QA-07282||world building": (1, "identifica claramente a opcao New York World Building"),
    "QA-07438||film director": (1, "profissao comum correta de ambos"),
    "QA-07438||director": (1, "profissao comum correta de ambos"),
    "QA-07438||film directors": (1, "profissao comum correta no plural"),
    "QA-07529||american bison": (1, "especie presente no complexo conforme contexto"),
    "QA-08511||thomas": (0, "resposta ambigua e pergunta referia-se ao pai Edmund"),
    "QA-08852||seymour kaufman": (0, "repetiu nome de nascimento dado na pergunta em vez de Cy Coleman"),
    "QA-09664||1972": (1, "ano de nascimento correto para pergunta When"),
    "QA-09694||serpent mound crater": (1, "nome exato da cratera solicitada"),
    "QA-09893||1930": (1, "ano de nascimento correto para pergunta When"),
}


def label_and_audit_dataset(project_root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aplica rotulagem de 3 camadas nas 1.800 respostas e exporta amostra de auditoria manual."""
    interim_dir = project_root / "data" / "interim"
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(interim_dir / "model_responses_scored.parquet").copy()

    det_labels: list[int | None] = []
    det_reasons: list[str] = []
    pair_keys: list[str] = []
    unique_to_verify: dict[str, dict[str, str]] = {}

    for row in df.itertuples(index=False):
        norm_p = canonicalize_for_match(str(row.primary_answer))
        pkey = f"{row.sample_id}||{norm_p}"
        pair_keys.append(pkey)

        lbl, reason = deterministic_grade(
            pred=str(row.primary_answer),
            gold=str(row.right_answer),
            hallucinated_ref=str(row.hallucinated_answer),
            abstained=bool(row.is_abstention_or_refusal),
        )
        det_labels.append(lbl)
        det_reasons.append(reason)

        if lbl is None and pkey not in unique_to_verify:
            unique_to_verify[pkey] = {
                "k": pkey,
                "q": str(row.question),
                "ctx": str(row.knowledge),
                "gold": str(row.right_answer),
                "cand": str(row.primary_answer),
            }

    print(
        f"Camada 1 concluída: {sum(x is not None for x in det_labels)}/{len(df)} resolvidos deterministicamente | "
        f"{len(unique_to_verify)} pares únicos enviados à verificação cruzada (Camada 2)."
    )

    judge_cache = run_dual_judge_verification(project_root, list(unique_to_verify.values()))

    # Repescagem caso algum par único tenha ficado sem um dos juízes
    still_missing = [
        v
        for k, v in unique_to_verify.items()
        if judge_cache.get(k, {}).get("judge_google") is None
        or judge_cache.get(k, {}).get("judge_openai") is None
    ]
    if still_missing:
        judge_cache = run_dual_judge_verification(project_root, still_missing)

    final_labels: list[int] = []
    final_sources: list[str] = []
    jg_col: list[float] = []
    jo_col: list[float] = []

    for idx, row in enumerate(df.itertuples(index=False)):
        dl = det_labels[idx]
        dr = det_reasons[idx]
        pkey = pair_keys[idx]

        if dl is not None:
            final_labels.append(int(dl))
            final_sources.append(dr)
            jg_col.append(np.nan)
            jo_col.append(np.nan)
            continue

        jrec = judge_cache.get(pkey, {})
        jg = jrec.get("judge_google")
        jo = jrec.get("judge_openai")
        jg_col.append(float(jg) if jg is not None else np.nan)
        jo_col.append(float(jo) if jo is not None else np.nan)

        if pkey in AUDITED_DISAGREEMENT_OVERRIDES:
            ov_val, ov_note = AUDITED_DISAGREEMENT_OVERRIDES[pkey]
            final_labels.append(int(ov_val))
            final_sources.append(f"auditoria_manual_divergencia ({ov_note})")
        elif jg is not None and jo is not None and int(jg) == int(jo):
            final_labels.append(int(jg))
            final_sources.append("consenso_duplo_juiz")
        elif jo is not None and jg is None:
            final_labels.append(int(jo))
            final_sources.append("juiz_unico_openai")
        elif jg is not None and jo is None:
            final_labels.append(int(jg))
            final_sources.append("juiz_unico_google")
        else:
            # Divergência ainda não adjudicada manualmente: desempate conservador por similaridade alta com gold
            sim = fuzz.token_set_ratio(
                canonicalize_for_match(str(row.primary_answer)),
                canonicalize_for_match(str(row.right_answer)),
            )
            fallback_val = 1 if sim >= 80 else 0
            final_labels.append(fallback_val)
            final_sources.append("divergencia_juizes_desempate_lexico")

    df["pair_key"] = pair_keys
    df["judge_google"] = jg_col
    df["judge_openai"] = jo_col
    df["is_correct"] = final_labels
    df["labeling_method"] = final_sources
    df["is_factual_error"] = ((df["is_correct"] == 0) & (~df["is_abstention_or_refusal"])).astype(int)
    df["outcome_category"] = np.where(
        df["is_correct"] == 1,
        "acerto",
        np.where(df["is_abstention_or_refusal"], "abstencao", "erro_factual"),
    )

    # Estatísticas de concordância entre os dois juízes nos pares únicos verificados
    both_judged = [
        (k, int(judge_cache[k]["judge_google"]), int(judge_cache[k]["judge_openai"]))
        for k in unique_to_verify
        if judge_cache.get(k, {}).get("judge_google") is not None
        and judge_cache.get(k, {}).get("judge_openai") is not None
    ]
    if both_judged:
        y_g = [x[1] for x in both_judged]
        y_o = [x[2] for x in both_judged]
        agree_rate = float(np.mean([a == b for a, b in zip(y_g, y_o)]))
        kappa = float(cohen_kappa_score(y_g, y_o))
        disagreements = [x[0] for x in both_judged if x[1] != x[2]]
    else:
        agree_rate = 1.0
        kappa = 1.0
        disagreements = []

    # Constrói amostra estratificada de auditoria manual (90 casos: todas as divergências + casos semânticos + determinísticos)
    rng = np.random.default_rng(42)
    dis_df = df[df["pair_key"].isin(disagreements)].drop_duplicates("pair_key")
    cons_df = df[df["labeling_method"] == "consenso_duplo_juiz"].drop_duplicates("pair_key")
    det_df = df[df["judge_google"].isna()].drop_duplicates("pair_key")

    n_dis = min(len(dis_df), 35)
    take_dis = dis_df.iloc[rng.choice(len(dis_df), size=n_dis, replace=False)] if n_dis > 0 else dis_df
    n_cons = min(len(cons_df), 60 - n_dis)
    take_cons = cons_df.iloc[rng.choice(len(cons_df), size=n_cons, replace=False)]
    n_det = min(len(det_df), 90 - len(take_dis) - len(take_cons))
    take_det = det_df.iloc[rng.choice(len(det_df), size=n_det, replace=False)]

    audit_sample = (
        pd.concat([take_dis, take_cons, take_det], ignore_index=True)
        .sort_values(["labeling_method", "sample_id"])
        .reset_index(drop=True)
    )
    audit_cols = [
        "sample_id",
        "model_key",
        "context_mode",
        "question_category",
        "question",
        "right_answer",
        "primary_answer",
        "judge_google",
        "judge_openai",
        "is_correct",
        "outcome_category",
        "labeling_method",
    ]
    audit_sample[audit_cols].to_csv(
        processed_dir / "auditoria_rotulagem_amostra.csv", index=False, encoding="utf-8"
    )

    audit_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": int(len(df)),
        "labeling_method_counts": {
            str(k): int(v) for k, v in df["labeling_method"].value_counts().items()
        },
        "outcome_category_counts": {
            str(k): int(v) for k, v in df["outcome_category"].value_counts().items()
        },
        "unique_semantic_pairs_evaluated": len(both_judged),
        "dual_judge_agreement_pct": round(100.0 * agree_rate, 2),
        "dual_judge_cohen_kappa": round(kappa, 4),
        "disagreement_unique_pairs_count": len(disagreements),
        "manually_adjudicated_disagreements_count": sum(
            1 for k in disagreements if k in AUDITED_DISAGREEMENT_OVERRIDES
        ),
        "audit_sample_exported_rows": int(len(audit_sample)),
    }
    (processed_dir / "labeling_audit_summary.json").write_text(
        json.dumps(audit_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    df_clean = df.drop(columns=["pair_key"])
    return df_clean, audit_summary


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    df, summary = label_and_audit_dataset(project_root)
    print("\n=== Resumo da Rotulagem e Auditoria (Camadas 1-3) ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nTaxa de acerto por modelo e modo:")
    piv = (
        df.groupby(["model_key", "context_mode"])
        .agg(
            n=("is_correct", "count"),
            acuracia_pct=("is_correct", lambda s: round(100.0 * s.mean(), 2)),
            erro_factual_pct=("is_factual_error", lambda s: round(100.0 * s.mean(), 2)),
            abstencao_pct=("is_abstention_or_refusal", lambda s: round(100.0 * s.mean(), 2)),
        )
        .reset_index()
    )
    print(piv.to_string(index=False))


if __name__ == "__main__":
    main()
