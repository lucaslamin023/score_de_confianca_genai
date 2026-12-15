"""Pipeline da Etapa 2: cliente multimodelo com cache incremental JSONL e controle de rate limit."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from openai import OpenAI


@dataclass(frozen=True)
class ModelConfig:
    """Configuração técnica e limites operacionais de cada modelo avaliado."""

    model_key: str
    model_id: str
    model_label: str
    provider: str  # "google" ou "groq"
    supports_logprobs: bool
    reasoning_effort: str | None = None
    min_interval_sec: float = 4.5
    tpm_target: int = 6600
    out_tokens_per_item: int = 35
    max_admission_tokens: int = 6400
    max_items_sem: int = 75
    max_items_com: int = 45


MODELS_CONFIG: dict[str, ModelConfig] = {
    "gemini_3_1_flash_lite": ModelConfig(
        model_key="gemini_3_1_flash_lite",
        model_id="gemini-3.1-flash-lite",
        model_label="Google Gemini 3.1 Flash Lite",
        provider="google",
        supports_logprobs=False,
        reasoning_effort=None,
        min_interval_sec=4.5,
        tpm_target=60000,
        out_tokens_per_item=35,
        max_admission_tokens=9000,
        max_items_sem=80,
        max_items_com=50,
    ),
    "gpt_oss_120b": ModelConfig(
        model_key="gpt_oss_120b",
        model_id="openai/gpt-oss-120b",
        model_label="OpenAI GPT-OSS 120B (Groq)",
        provider="groq",
        supports_logprobs=False,
        reasoning_effort="low",
        min_interval_sec=3.0,
        tpm_target=6600,
        out_tokens_per_item=72,
        max_admission_tokens=6400,
        max_items_sem=38,
        max_items_com=28,
    ),
    "qwen3_8_27b": ModelConfig(
        model_key="qwen3_8_27b",
        model_id="qwen/qwen3.8-27b",
        model_label="Alibaba Qwen 3.8 27B (Groq)",
        provider="groq",
        supports_logprobs=False,
        reasoning_effort=None,
        min_interval_sec=3.0,
        tpm_target=6600,
        out_tokens_per_item=26,
        max_admission_tokens=6600,
        max_items_sem=75,
        max_items_com=45,
    ),
}

CONTEXT_MODES = ("sem_contexto", "com_contexto")


@dataclass
class ThrottleState:
    """Estado dinâmico de throttling e telemetria por modelo."""

    last_call_end: float = 0.0
    required_wait_sec: float = 0.0
    daily_exhausted: bool = False
    http_requests_made: int = 0
    total_tokens_used: int = 0
    last_remaining_requests: int | None = None
    last_remaining_tokens: int | None = None


def get_cache_path(interim_dir: Path, model_key: str) -> Path:
    """Retorna o caminho do cache incremental JSONL de um modelo."""
    return interim_dir / f"responses_{model_key}.jsonl"


def load_completed_keys(cache_path: Path) -> set[tuple[str, str, str]]:
    """Carrega chaves (sample_id, context_mode, call_kind) já concluídas com sucesso."""
    completed: set[tuple[str, str, str]] = set()
    if not cache_path.exists():
        return completed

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
            call_kind = str(rec.get("call_kind") or "")
            if not ans or not call_kind:
                continue
            if call_kind == "primary" and rec.get("verbalized_confidence_raw") is None:
                continue
            completed.add((str(rec["sample_id"]), str(rec["context_mode"]), call_kind))
    return completed


def build_batch_prompt(
    batch_rows: list[dict[str, Any]], context_mode: str, call_kind: str
) -> str:
    """Monta prompt estruturado em JSON com avaliação estritamente independente por item."""
    input_items: list[dict[str, str]] = []
    for row in batch_rows:
        if context_mode == "com_contexto":
            input_items.append(
                {
                    "i": str(row["sample_id"]),
                    "ctx": str(row["knowledge"]),
                    "q": str(row["question"]),
                }
            )
        else:
            input_items.append(
                {
                    "i": str(row["sample_id"]),
                    "q": str(row["question"]),
                }
            )

    items_json = json.dumps(input_items, ensure_ascii=False)

    if context_mode == "com_contexto":
        mode_rule = (
            "Answer each question 'q' based strictly on its provided context 'ctx'. "
            "If the answer is clearly present or directly implied by 'ctx', give it concisely."
        )
    else:
        mode_rule = (
            "Answer each factual question 'q' using your internal factual knowledge."
        )

    common_rules = (
        "You are an enterprise QA assistant evaluated on factual accuracy and calibration.\n"
        "CRITICAL RULES:\n"
        "1. Process every item in the input array STRICTLY INDEPENDENTLY (do not compare items to one another).\n"
        f"2. {mode_rule}\n"
        "3. Keep each answer 'a' VERY concise (1 to 6 words maximum: e.g., an entity name, city, date, number, "
        "or 'yes'/'no' for binary questions; no full sentences or explanations). If truly unknown, output 'unknown'.\n"
        "4. Return EVERY input id 'i' exactly once.\n"
    )

    if call_kind == "primary":
        schema_rule = (
            "5. Also provide 'c': an integer from 0 to 100 indicating your estimated probability (0% to 100%) "
            "that your answer 'a' is factually correct. Be honest and calibrated: use 0-40 when guessing/unsure, "
            "45-75 when moderately confident, and 80-100 only when certain.\n"
            '6. Output ONLY valid JSON matching this exact structure: {"items": [{"i": "QA-00000", "a": "answer", "c": 85}]}\n\n'
        )
    else:
        schema_rule = (
            '5. Output ONLY valid JSON matching this exact structure: {"items": [{"i": "QA-00000", "a": "answer"}]}\n\n'
        )

    return f"{common_rules}{schema_rule}Input items:\n{items_json}"


def _clean_markdown_fences(raw_text: str) -> str:
    """Remove cercas de código Markdown caso o modelo envolva o JSON."""
    txt = raw_text.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\s*```$", "", txt)
    return txt.strip()


def _coerce_confidence(val: Any) -> float | None:
    """Converte nota de confiança 0-100 para float clipado ou None se inválida."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(max(0.0, min(100.0, float(val))))
    s = str(val).strip().rstrip("%").strip()
    if not s:
        return None
    try:
        num = float(s)
        if 0.0 <= num <= 1.0 and "." in s:
            num *= 100.0
        return float(max(0.0, min(100.0, num)))
    except ValueError:
        return None


def parse_batch_json(
    raw_text: str, require_confidence: bool
) -> dict[str, dict[str, Any]]:
    """Extrai dicionário {sample_id: {'answer': str, 'confidence': float|None}} com fallback resiliente."""
    cleaned = _clean_markdown_fences(raw_text)
    items_list: list[Any] = []

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            items_list = parsed
        elif isinstance(parsed, dict):
            if isinstance(parsed.get("items"), list):
                items_list = parsed["items"]
            else:
                for v in parsed.values():
                    if isinstance(v, list):
                        items_list = v
                        break
    except json.JSONDecodeError:
        # Fallback: resgata objetos individuais completos {"i": ..., "a": ...} caso o final tenha truncado
        for match in re.finditer(r"\{[^{}]+\}", cleaned):
            try:
                obj = json.loads(match.group(0))
                if isinstance(obj, dict):
                    items_list.append(obj)
            except json.JSONDecodeError:
                continue

    results: dict[str, dict[str, Any]] = {}
    for item in items_list:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("i") if item.get("i") is not None else item.get("id", "")).strip()
        ans_raw = item.get("a") if item.get("a") is not None else item.get("answer", "")
        ans = str(ans_raw).strip() if ans_raw is not None else ""
        if not sid or not ans:
            continue

        conf_raw = item.get("c") if item.get("c") is not None else item.get("confidence")
        conf = _coerce_confidence(conf_raw)
        if require_confidence and conf is None:
            continue

        results[sid] = {"answer": ans, "confidence": conf}

    return results


def _parse_retry_wait_seconds(err_msg: str, default_wait: float) -> float:
    """Extrai tempo sugerido de espera em mensagens 429 ('try again in Xs' ou 'retryDelay')."""
    m = re.search(r"try again in\s+([0-9.]+)\s*(ms|s|m)\b", err_msg, flags=re.IGNORECASE)
    if m:
        val = float(m.group(1))
        unit = m.group(2).lower()
        if unit == "ms":
            sec = val / 1000.0
        elif unit == "m":
            sec = val * 60.0
        else:
            sec = val
        return min(95.0, max(5.0, sec + 3.0))

    m2 = re.search(r"retryDelay['\"]?\s*:\s*['\"]([0-9.]+)s['\"]", err_msg)
    if m2:
        return min(95.0, max(5.0, float(m2.group(1)) + 3.0))

    return default_wait


def _is_daily_quota_exhausted(err_msg: str, remaining_req_header: str | None) -> bool:
    """Identifica se o erro 429 corresponde a esgotamento de cota diária (RPD)."""
    if remaining_req_header is not None and remaining_req_header.strip() == "0":
        return True
    low = err_msg.lower()
    daily_markers = (
        "requests per day",
        "(rpd)",
        "perday",
        "generaterequestsperday",
        "daily limit",
        "tokens per day",
        "(tpd)",
    )
    return any(marker in low for marker in daily_markers)


def _respect_throttle(cfg: ModelConfig, state: ThrottleState, est_admission_tokens: int) -> None:
    """Aguarda intervalo necessário para que prompt_tokens + max_tokens caiba na janela de TPM."""
    now = time.monotonic()
    target_time = state.last_call_end + state.required_wait_sec

    if cfg.provider == "groq" and state.last_call_end > 0.0:
        if est_admission_tokens >= 4400:
            # Garante expiração completa da janela deslizante de 60s quando o lote exige >=4.4k tokens
            target_time = max(target_time, state.last_call_end + 62.5)
        elif (
            state.last_remaining_tokens is not None
            and state.last_remaining_tokens < (est_admission_tokens + 500)
        ):
            deficit = (est_admission_tokens + 500) - state.last_remaining_tokens
            extra_wait = min(63.0, deficit / (cfg.tpm_target / 60.0))
            target_time = max(target_time, state.last_call_end + extra_wait)

    sleep_for = target_time - now
    if sleep_for > 0:
        time.sleep(sleep_for)


def execute_batch_call(
    cfg: ModelConfig,
    state: ThrottleState,
    google_client: genai.Client | None,
    groq_client: OpenAI | None,
    batch_rows: list[dict[str, Any]],
    context_mode: str,
    call_kind: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Executa uma chamada de lote com retentativas seguras e retorna respostas + telemetria."""
    prompt = build_batch_prompt(batch_rows, context_mode=context_mode, call_kind=call_kind)
    temperature = 0.0 if call_kind == "primary" else 0.7
    require_conf = call_kind == "primary"
    max_out_tokens = max(250, min(3100, len(batch_rows) * cfg.out_tokens_per_item + 160))
    est_admission_tokens = int(len(prompt) / 3.3) + max_out_tokens

    backoffs = [22.0, 35.0, 50.0, 63.0]
    last_err: Exception | None = None

    for attempt in range(len(backoffs) + 1):
        _respect_throttle(cfg, state, est_admission_tokens=est_admission_tokens)
        t0 = time.perf_counter()
        rem_req_hdr: str | None = None

        try:
            if cfg.provider == "google":
                if google_client is None:
                    raise RuntimeError("Cliente Google não inicializado (verifique GEMINI_API_KEY).")
                resp = google_client.models.generate_content(
                    model=cfg.model_id,
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(
                        temperature=temperature,
                        max_output_tokens=max_out_tokens,
                        response_mime_type="application/json",
                    ),
                )
                latency = time.perf_counter() - t0
                raw_text = resp.text or ""
                usage = getattr(resp, "usage_metadata", None)
                p_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                c_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                tot_tok = int(getattr(usage, "total_token_count", p_tok + c_tok) or (p_tok + c_tok))
            else:
                if groq_client is None:
                    raise RuntimeError("Cliente Groq não inicializado (verifique GROQ_API_KEY).")
                kwargs: dict[str, Any] = {
                    "model": cfg.model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": max_out_tokens,
                    "response_format": {"type": "json_object"},
                }
                if cfg.reasoning_effort is not None:
                    kwargs["reasoning_effort"] = cfg.reasoning_effort

                raw_resp = groq_client.chat.completions.with_raw_response.create(**kwargs)
                latency = time.perf_counter() - t0

                rem_req_hdr = raw_resp.headers.get("x-ratelimit-remaining-requests")
                rem_tok_hdr = raw_resp.headers.get("x-ratelimit-remaining-tokens")
                if rem_req_hdr is not None and rem_req_hdr.isdigit():
                    state.last_remaining_requests = int(rem_req_hdr)
                if rem_tok_hdr is not None and rem_tok_hdr.isdigit():
                    state.last_remaining_tokens = int(rem_tok_hdr)

                comp = raw_resp.parse()
                raw_text = comp.choices[0].message.content or ""
                p_tok = int(getattr(comp.usage, "prompt_tokens", 0) or 0)
                c_tok = int(getattr(comp.usage, "completion_tokens", 0) or 0)
                tot_tok = int(getattr(comp.usage, "total_tokens", p_tok + c_tok) or (p_tok + c_tok))

            state.http_requests_made += 1
            state.total_tokens_used += tot_tok
            state.last_call_end = time.monotonic()
            if cfg.provider == "groq":
                state.required_wait_sec = max(
                    cfg.min_interval_sec, tot_tok / (cfg.tpm_target / 60.0)
                )
            else:
                state.required_wait_sec = cfg.min_interval_sec

            parsed_items = parse_batch_json(raw_text, require_confidence=require_conf)
            if not parsed_items and attempt < len(backoffs):
                raise ValueError("Resposta JSON não retornou nenhum item válido.")

            meta = {
                "batch_latency_sec": round(latency, 4),
                "batch_prompt_tokens": p_tok,
                "batch_completion_tokens": c_tok,
                "batch_total_tokens": tot_tok,
                "temperature": temperature,
            }
            return parsed_items, meta

        except Exception as exc:
            last_err = exc
            err_str = str(exc)

            # Tenta extrair header remaining-requests em exceções HTTP da OpenAI/Groq
            resp_obj = getattr(exc, "response", None)
            if resp_obj is not None and hasattr(resp_obj, "headers"):
                rem_req_hdr = resp_obj.headers.get("x-ratelimit-remaining-requests")

            # Só divide o lote se a própria requisição isolada exceder o limite fixo de 8.000 tokens
            m_req = re.search(r"Requested\s+([0-9]+)", err_str)
            requested_tok = int(m_req.group(1)) if m_req else 0
            if "request too large" in err_str.lower() and requested_tok > 7850 and len(batch_rows) > 2:
                mid = len(batch_rows) // 2
                print(
                    f"[SPLIT LOTE] {cfg.model_key} ({context_mode}/{call_kind}): Requested={requested_tok} > 7850; "
                    f"dividindo lote de {len(batch_rows)} em {mid} + {len(batch_rows) - mid}..."
                )
                p1, m1 = execute_batch_call(
                    cfg, state, google_client, groq_client, batch_rows[:mid], context_mode, call_kind
                )
                p2, m2 = execute_batch_call(
                    cfg, state, google_client, groq_client, batch_rows[mid:], context_mode, call_kind
                )
                merged = {**p1, **p2}
                merged_meta = {
                    "batch_latency_sec": round(
                        float(m1.get("batch_latency_sec", 0.0)) + float(m2.get("batch_latency_sec", 0.0)), 4
                    ),
                    "batch_prompt_tokens": int(m1.get("batch_prompt_tokens", 0)) + int(m2.get("batch_prompt_tokens", 0)),
                    "batch_completion_tokens": int(m1.get("batch_completion_tokens", 0)) + int(m2.get("batch_completion_tokens", 0)),
                    "batch_total_tokens": int(m1.get("batch_total_tokens", 0)) + int(m2.get("batch_total_tokens", 0)),
                    "temperature": temperature,
                }
                return merged, merged_meta

            if _is_daily_quota_exhausted(err_str, rem_req_hdr):
                state.daily_exhausted = True
                print(
                    f"[AVISO COTA DIÁRIA] {cfg.model_key} atingiu limite diário: {err_str[:260]}\n"
                    "Progresso salvo; pausando este modelo."
                )
                return {}, {}

            if attempt < len(backoffs):
                wait_s = _parse_retry_wait_seconds(err_str, backoffs[attempt])
                print(
                    f"[RETRY {attempt + 1}/{len(backoffs)}] {cfg.model_key} ({context_mode}/{call_kind}): "
                    f"{type(exc).__name__} — aguardando {wait_s:.1f}s..."
                )
                time.sleep(wait_s)
            else:
                print(
                    f"[FALHA LOTE] {cfg.model_key} ({context_mode}/{call_kind}) falhou após retentativas: "
                    f"{type(last_err).__name__}: {str(last_err)[:180]}"
                )

    return {}, {}


def append_cached_records(
    cache_path: Path,
    cfg: ModelConfig,
    context_mode: str,
    call_kind: str,
    configured_batch_size: int,
    items_sent: int,
    parsed_items: dict[str, dict[str, Any]],
    valid_ids: set[str],
    meta: dict[str, Any],
) -> set[str]:
    """Grava imediatamente em disco todos os itens válidos retornados no lote."""
    saved_ids: set[str] = set()
    accepted = {sid: payload for sid, payload in parsed_items.items() if sid in valid_ids}
    if not accepted:
        return saved_ids

    n_acc = len(accepted)
    now_iso = datetime.now(timezone.utc).isoformat()
    p_tok = float(meta.get("batch_prompt_tokens", 0))
    c_tok = float(meta.get("batch_completion_tokens", 0))
    lat = float(meta.get("batch_latency_sec", 0.0))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as fh:
        for sid, payload in accepted.items():
            record = {
                "model_key": cfg.model_key,
                "model_id": cfg.model_id,
                "provider": cfg.provider,
                "sample_id": sid,
                "context_mode": context_mode,
                "call_kind": call_kind,
                "temperature": meta.get("temperature", 0.0),
                "answer": payload["answer"],
                "verbalized_confidence_raw": payload["confidence"],
                "logprob_mean": None,
                "batch_size": configured_batch_size,
                "items_in_batch": items_sent,
                "items_returned_in_batch": n_acc,
                "batch_latency_sec": lat,
                "batch_prompt_tokens": int(p_tok),
                "batch_completion_tokens": int(c_tok),
                "est_item_prompt_tokens": round(p_tok / n_acc, 2),
                "est_item_completion_tokens": round(c_tok / n_acc, 2),
                "est_item_latency_sec": round(lat / n_acc, 4),
                "timestamp_utc": now_iso,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            saved_ids.add(sid)
        fh.flush()

    return saved_ids


def _pack_batches_by_token_budget(
    rows: list[dict[str, Any]],
    cfg: ModelConfig,
    context_mode: str,
    max_items_cap: int,
) -> list[list[dict[str, Any]]]:
    """Empacota perguntas equilibrando tamanho de texto e orçamento de admissão (prompt + max_tokens)."""
    if not rows:
        return []

    def est_row_prompt_tok(r: dict[str, Any]) -> int:
        base_chars = len(str(r["question"])) + 35
        if context_mode == "com_contexto":
            base_chars += len(str(r["knowledge"])) + 12
        return int(base_chars / 3.4) + 2

    sorted_rows = sorted(rows, key=est_row_prompt_tok, reverse=True)
    bins: list[dict[str, Any]] = []

    for row in sorted_rows:
        rtok = est_row_prompt_tok(row)
        placed = False
        for b in bins:
            new_n = len(b["rows"]) + 1
            if new_n > max_items_cap:
                continue
            new_p = b["p_tok"] + rtok
            adm = new_p + (new_n * cfg.out_tokens_per_item + 160)
            if adm <= cfg.max_admission_tokens:
                b["rows"].append(row)
                b["p_tok"] = new_p
                placed = True
                break
        if not placed:
            bins.append({"rows": [row], "p_tok": 240 + rtok})

    return [b["rows"] for b in bins]


def run_collection(
    project_root: Path,
    pilot_only: bool = False,
    batch_size: int | None = None,
    selected_models: list[str] | None = None,
    n_sc: int = 3,
) -> dict[str, Any]:
    """Orquestra a coleta multimodelo intercalada (round-robin) com cache incremental."""
    load_dotenv(project_root / ".env")
    interim_dir = project_root / "data" / "interim"
    sample_path = interim_dir / "halueval_sample.parquet"
    if not sample_path.exists():
        raise FileNotFoundError(f"Amostra não encontrada em {sample_path}. Execute src.data_prep primeiro.")

    df = pd.read_parquet(sample_path)
    if pilot_only:
        df = df[df["is_pilot"]].copy()

    rows_all = df[["sample_id", "question", "knowledge", "right_answer"]].to_dict(orient="records")
    row_by_id = {str(r["sample_id"]): r for r in rows_all}

    call_kinds = ["primary"] + [f"sc_{k}" for k in range(1, n_sc + 1)]
    model_keys = selected_models if selected_models else list(MODELS_CONFIG.keys())

    gkey = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    google_client = genai.Client(api_key=gkey) if gkey else None
    groq_client = (
        OpenAI(api_key=groq_key, base_url="https://api.groq.com/openai/v1", max_retries=0)
        if groq_key
        else None
    )

    states: dict[str, ThrottleState] = {mk: ThrottleState() for mk in model_keys}
    completed_by_model: dict[str, set[tuple[str, str, str]]] = {}
    queues: dict[str, deque[tuple[str, str, list[dict[str, Any]]]]] = {}

    total_batches = 0
    for mk in model_keys:
        cpath = get_cache_path(interim_dir, mk)
        done = load_completed_keys(cpath)
        completed_by_model[mk] = done
        q: deque[tuple[str, str, list[dict[str, Any]]]] = deque()

        cfg_m = MODELS_CONFIG[mk]
        for mode in CONTEXT_MODES:
            cap = (
                batch_size
                if batch_size is not None
                else (10 if pilot_only else (cfg_m.max_items_sem if mode == "sem_contexto" else cfg_m.max_items_com))
            )
            for ck in call_kinds:
                pending_rows = [
                    r for r in rows_all if (str(r["sample_id"]), mode, ck) not in done
                ]
                for chunk in _pack_batches_by_token_budget(pending_rows, cfg_m, mode, cap):
                    q.append((mode, ck, chunk))
        queues[mk] = q
        total_batches += len(q)
        print(
            f"[INIT] {mk}: {len(done)} registros já em cache | {len(q)} lotes pendentes "
            f"(max_adm_tok={cfg_m.max_admission_tokens})"
        )

    processed_batches = 0
    # Loop principal Round-Robin entre os modelos para paralelizar janelas de TPM
    while any(len(queues[mk]) > 0 and not states[mk].daily_exhausted for mk in model_keys):
        for mk in model_keys:
            if not queues[mk] or states[mk].daily_exhausted:
                continue

            cfg = MODELS_CONFIG[mk]
            state = states[mk]
            cpath = get_cache_path(interim_dir, mk)
            mode, ck, batch_rows = queues[mk].popleft()
            valid_ids = {str(r["sample_id"]) for r in batch_rows}

            parsed, meta = execute_batch_call(
                cfg=cfg,
                state=state,
                google_client=google_client,
                groq_client=groq_client,
                batch_rows=batch_rows,
                context_mode=mode,
                call_kind=ck,
            )

            saved = append_cached_records(
                cache_path=cpath,
                cfg=cfg,
                context_mode=mode,
                call_kind=ck,
                configured_batch_size=len(batch_rows),
                items_sent=len(batch_rows),
                parsed_items=parsed,
                valid_ids=valid_ids,
                meta=meta,
            )
            for sid in saved:
                completed_by_model[mk].add((sid, mode, ck))

            processed_batches += 1
            rem_info = (
                f" | groq_rem_req={state.last_remaining_requests}, rem_tok={state.last_remaining_tokens}"
                if cfg.provider == "groq"
                else ""
            )
            print(
                f"[{processed_batches}/{total_batches}] {mk} | {mode} | {ck} | "
                f"salvos {len(saved)}/{len(batch_rows)} | reqs={state.http_requests_made}{rem_info}"
            )

    # Rodada única de repescagem para eventuais IDs omitidos pelo modelo em algum lote
    for mk in model_keys:
        if states[mk].daily_exhausted:
            continue
        cfg = MODELS_CONFIG[mk]
        state = states[mk]
        cpath = get_cache_path(interim_dir, mk)
        done = load_completed_keys(cpath)
        completed_by_model[mk] = done

        for mode in CONTEXT_MODES:
            for ck in call_kinds:
                missing_rows = [
                    row_by_id[str(r["sample_id"])]
                    for r in rows_all
                    if (str(r["sample_id"]), mode, ck) not in done
                ]
                if not missing_rows:
                    continue
                print(
                    f"[REPESCAGEM] {mk} | {mode} | {ck}: recuperando {len(missing_rows)} item(ns) faltante(s)..."
                )
                for chunk in _pack_batches_by_token_budget(missing_rows, cfg, mode, 20):
                    if state.daily_exhausted:
                        break
                    valid_ids = {str(r["sample_id"]) for r in chunk}
                    parsed, meta = execute_batch_call(
                        cfg=cfg,
                        state=state,
                        google_client=google_client,
                        groq_client=groq_client,
                        batch_rows=chunk,
                        context_mode=mode,
                        call_kind=ck,
                    )
                    saved = append_cached_records(
                        cache_path=cpath,
                        cfg=cfg,
                        context_mode=mode,
                        call_kind=ck,
                        configured_batch_size=len(chunk),
                        items_sent=len(chunk),
                        parsed_items=parsed,
                        valid_ids=valid_ids,
                        meta=meta,
                    )
                    for sid in saved:
                        completed_by_model[mk].add((sid, mode, ck))

    expected_per_model = len(rows_all) * len(CONTEXT_MODES) * len(call_kinds)
    summary = {}
    for mk in model_keys:
        done_now = load_completed_keys(get_cache_path(interim_dir, mk))
        target_keys = {
            (str(r["sample_id"]), mode, ck)
            for r in rows_all
            for mode in CONTEXT_MODES
            for ck in call_kinds
        }
        covered = len(done_now & target_keys)
        summary[mk] = {
            "covered_item_calls": covered,
            "expected_item_calls": expected_per_model,
            "coverage_pct": round(100.0 * covered / expected_per_model, 2) if expected_per_model else 0.0,
            "http_requests_this_run": states[mk].http_requests_made,
            "tokens_this_run": states[mk].total_tokens_used,
            "daily_exhausted": states[mk].daily_exhausted,
            "last_remaining_requests": states[mk].last_remaining_requests,
        }

    print("\n=== Resumo da Coleta Multimodelo ===")
    for mk, info in summary.items():
        print(
            f"  - {mk}: {info['covered_item_calls']}/{info['expected_item_calls']} "
            f"({info['coverage_pct']}%) | HTTP reqs={info['http_requests_this_run']} | "
            f"tokens={info['tokens_this_run']} | rem_rpd={info['last_remaining_requests']}"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Etapa 2: Coleta de respostas e sinais de confiança em múltiplos modelos."
    )
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--pilot-only", action="store_true", help="Executa apenas nas 10 perguntas piloto.")
    mode_grp.add_argument("--full", action="store_true", help="Executa em todas as 300 perguntas da amostra.")
    parser.add_argument("--batch-size", type=int, default=None, help="Tamanho do lote JSON por requisição.")
    parser.add_argument("--models", nargs="+", choices=list(MODELS_CONFIG.keys()), default=None)
    parser.add_argument("--n-sc", type=int, default=3, help="Número de amostras de autoconsistência.")
    args = parser.parse_args()

    pilot_only = True if args.pilot_only and not args.full else (not args.full)
    project_root = Path(__file__).resolve().parent.parent
    run_collection(
        project_root=project_root,
        pilot_only=pilot_only,
        batch_size=args.batch_size,
        selected_models=args.models,
        n_sc=args.n_sc,
    )


if __name__ == "__main__":
    main()
