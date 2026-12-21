"""Etapa 3 (Fase Analyze): Calibração, discriminação, score combinado, simulação financeira e figuras."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.answer_labeling import label_and_audit_dataset

# Preços comerciais públicos de referência (USD por 1 milhão de tokens) para simulação corporativa em escala
USD_TO_BRL = 5.80
API_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "gemini_3_1_flash_lite": {"input": 0.075, "output": 0.30},
    "qwen3_8_27b": {"input": 0.20, "output": 0.60},
    "gpt_oss_120b": {"input": 0.60, "output": 2.40},
}

MODEL_SHORT_LABELS: dict[str, str] = {
    "gemini_3_1_flash_lite": "Gemini 3.1 Flash Lite",
    "gpt_oss_120b": "GPT-OSS 120B",
    "qwen3_8_27b": "Qwen 3.8 27B",
}

MODE_LABELS: dict[str, str] = {
    "sem_contexto": "Sem Contexto (Closed-Book)",
    "com_contexto": "Com Contexto (RAG)",
}

SCORE_LABELS: dict[str, str] = {
    "score_verbalized": "Confiança Verbalizada",
    "score_sc_exact": "Autoconsistência Exata (N=3)",
    "score_sc_similarity": "Autoconsistência Semântica (N=3)",
    "score_groundedness": "Groundedness vs. Contexto",
    "score_fast_1call": "Score Rápido Calibrado (1 Chamada)",
    "score_combined_logreg": "Score Combinado (Regressão Logística)",
}

CATEGORY_LABELS: dict[str, str] = {
    "fato_conceito_geral": "Fato / Conceito Geral",
    "comparacao_escolha": "Comparação / Escolha",
    "temporal_numerica": "Temporal / Numérica",
    "entidade_pessoa_local": "Entidade (Pessoa/Local)",
    "verificacao_binaria": "Verificação Binária (Sim/Não)",
}

RISK_SCENARIOS: dict[str, dict[str, Any]] = {
    "baixo_risco_5x": {
        "label": "Baixo Risco (5:1 — Helpdesk Interno)",
        "cost_review_brl": 6.00,
        "cost_error_brl": 30.00,
        "ratio": 5,
    },
    "medio_risco_20x": {
        "label": "Médio Risco (20:1 — Suporte ao Cliente)",
        "cost_review_brl": 6.00,
        "cost_error_brl": 120.00,
        "ratio": 20,
    },
    "alto_risco_50x": {
        "label": "Alto Risco (50:1 — Financeiro / Regulado)",
        "cost_review_brl": 6.00,
        "cost_error_brl": 300.00,
        "ratio": 50,
    },
}

DEFAULT_MONTHLY_VOLUME = 100_000


def enrich_operational_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona features auxiliares e custos unitários de API em R$ por interação."""
    out = df.copy()
    out["ans_word_count_gen"] = out["primary_answer"].astype(str).str.split().str.len().clip(lower=1)
    out["log_ans_words"] = np.log1p(out["ans_word_count_gen"].astype(float))
    out["abstention_num"] = out["is_abstention_or_refusal"].astype(float)

    # Cálculo do custo comercial estimado de API por chamada individual (1 chamada vs 1+3 chamadas)
    cost_1call_brl: list[float] = []
    cost_4calls_brl: list[float] = []
    for row in out.itertuples(index=False):
        pricing = API_PRICING_USD_PER_1M[str(row.model_key)]
        in_rate = pricing["input"] / 1_000_000.0
        out_rate = pricing["output"] / 1_000_000.0

        c1_usd = float(row.primary_prompt_tokens) * in_rate + float(row.primary_completion_tokens) * out_rate
        # Nas 3 chamadas SC extras, o prompt tem praticamente o mesmo tamanho e o output é ~85% do primary
        extra_tokens = max(0.0, float(row.total_4calls_tokens) - (float(row.primary_prompt_tokens) + float(row.primary_completion_tokens)))
        # Aproximação proporcional entre prompt e completion nas 3 chamadas SC
        p_share = float(row.primary_prompt_tokens) / max(1.0, float(row.primary_prompt_tokens) + float(row.primary_completion_tokens))
        c_extra_usd = (extra_tokens * p_share) * in_rate + (extra_tokens * (1.0 - p_share)) * out_rate

        cost_1call_brl.append((c1_usd) * USD_TO_BRL)
        cost_4calls_brl.append((c1_usd + c_extra_usd) * USD_TO_BRL)

    out["api_cost_1call_brl"] = np.round(cost_1call_brl, 6)
    out["api_cost_4calls_brl"] = np.round(cost_4calls_brl, 6)
    return out


def fit_predict_combined_scores(df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Treina Regressão Logística sem vazamento de dados (agrupada por sample_id):
    1) Predições Out-Of-Fold (5-fold StratifiedKFold no nível da pergunta sample_id) para todas as 1.800 linhas.
    2) Validação em split estrito Treino (60% = 180 perguntas) / Teste (40% = 120 perguntas).
    """
    out = df.copy()
    questions_df = (
        out[["sample_id", "question_category"]]
        .drop_duplicates("sample_id")
        .sort_values("sample_id")
        .reset_index(drop=True)
    )

    # 1. Folds no nível de sample_id (garante que a mesma pergunta nunca vaze entre treino e validação)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_map: dict[str, int] = {}
    for fold_idx, (_, val_idx) in enumerate(
        skf.split(questions_df["sample_id"], questions_df["question_category"])
    ):
        for sid in questions_df.iloc[val_idx]["sample_id"]:
            fold_map[str(sid)] = fold_idx

    # 2. Split fixo 60/40 no nível de sample_id para auditoria complementar de holdout
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=seed)
    train_q_idx, test_q_idx = next(
        sss.split(questions_df["sample_id"], questions_df["question_category"])
    )
    test_sids = set(questions_df.iloc[test_q_idx]["sample_id"].astype(str))

    out["cv_fold"] = out["sample_id"].astype(str).map(fold_map)
    out["split_60_40"] = np.where(out["sample_id"].astype(str).isin(test_sids), "test_40", "train_60")
    out["score_combined_logreg"] = np.nan
    out["score_fast_1call"] = np.nan
    out["score_combined_holdout"] = np.nan

    coef_report: dict[str, Any] = {}

    for (mk, mode), grp_idx in out.groupby(["model_key", "context_mode"]).groups.items():
        sub = out.loc[grp_idx].copy()
        if mode == "com_contexto":
            full_feats = [
                "score_verbalized",
                "score_sc_similarity",
                "score_sc_exact",
                "score_groundedness",
                "abstention_num",
                "log_ans_words",
            ]
            fast_feats = [
                "score_verbalized",
                "score_groundedness",
                "abstention_num",
                "log_ans_words",
            ]
        else:
            full_feats = [
                "score_verbalized",
                "score_sc_similarity",
                "score_sc_exact",
                "abstention_num",
                "log_ans_words",
            ]
            fast_feats = [
                "score_verbalized",
                "abstention_num",
                "log_ans_words",
            ]

        y = sub["is_correct"].to_numpy(dtype=int)
        oof_full = np.zeros(len(sub), dtype=float)
        oof_fast = np.zeros(len(sub), dtype=float)

        for f in range(5):
            tr_mask = (sub["cv_fold"] != f).to_numpy()
            va_mask = (sub["cv_fold"] == f).to_numpy()

            pipe_full = Pipeline(
                [("scaler", StandardScaler()), ("clf", LogisticRegression(alpha=1.25, random_state=seed))]
            )
            pipe_full.fit(sub.loc[tr_mask, full_feats], y[tr_mask])
            oof_full[va_mask] = pipe_full.predict_proba(sub.loc[va_mask, full_feats])[:, 1]

            pipe_fast = Pipeline(
                [("scaler", StandardScaler()), ("clf", LogisticRegression(alpha=1.25, random_state=seed))]
            )
            pipe_fast.fit(sub.loc[tr_mask, fast_feats], y[tr_mask])
            oof_fast[va_mask] = pipe_fast.predict_proba(sub.loc[va_mask, fast_feats])[:, 1]

        out.loc[grp_idx, "score_combined_logreg"] = np.round(oof_full, 4)
        out.loc[grp_idx, "score_fast_1call"] = np.round(oof_fast, 4)

        # Holdout 60/40 e coeficientes padronizados ajustados no treino 60%
        tr60 = (sub["split_60_40"] == "train_60").to_numpy()
        te40 = (sub["split_60_40"] == "test_40").to_numpy()
        pipe_hold = Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(alpha=1.25, random_state=seed))]
        )
        pipe_hold.fit(sub.loc[tr60, full_feats], y[tr60])
        hold_preds = np.full(len(sub), np.nan)
        hold_preds[te40] = np.round(pipe_hold.predict_proba(sub.loc[te40, full_feats])[:, 1], 4)
        out.loc[grp_idx, "score_combined_holdout"] = hold_preds

        clf_step: LogisticRegression = pipe_hold.named_steps["clf"]
        coef_dict = {
            feat: round(float(c), 4) for feat, c in zip(full_feats, clf_step.coef_[0])
        }
        hold_auroc = float(roc_auc_score(y[te40], hold_preds[te40]))
        oof_te_auroc = float(roc_auc_score(y[te40], oof_full[te40]))
        coef_report[f"{mk}__{mode}"] = {
            "model_key": str(mk),
            "context_mode": str(mode),
            "intercept": round(float(clf_step.intercept_[0]), 4),
            "standardized_coefficients": coef_dict,
            "holdout_40_auroc": round(hold_auroc, 4),
            "oof_on_holdout_40_auroc": round(oof_te_auroc, 4),
        }

    return out, coef_report


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, float, list[dict[str, Any]]]:
    """Calcula ECE (Expected Calibration Error), MCE e tabela das faixas de calibração."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_rows: list[dict[str, Any]] = []
    n_total = len(y_true)

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            gap = abs(acc - conf)
            ece += (cnt / n_total) * gap
            if cnt >= 5:
                mce = max(mce, gap)
            bin_rows.append(
                {
                    "bin_index": i,
                    "bin_label": f"{int(round(lo*100))}–{int(round(hi*100))}%",
                    "bin_mid": round((lo + hi) / 2.0, 3),
                    "count": cnt,
                    "mean_confidence": round(conf, 4),
                    "empirical_accuracy": round(acc, 4),
                    "abs_calibration_gap": round(gap, 4),
                }
            )
        else:
            bin_rows.append(
                {
                    "bin_index": i,
                    "bin_label": f"{int(round(lo*100))}–{int(round(hi*100))}%",
                    "bin_mid": round((lo + hi) / 2.0, 3),
                    "count": 0,
                    "mean_confidence": None,
                    "empirical_accuracy": None,
                    "abs_calibration_gap": None,
                }
            )

    return float(ece), float(mce), bin_rows


def _bootstrap_metric_cis(
    y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 800, seed: int = 42
) -> dict[str, tuple[float, float]]:
    """Calcula intervalos de confiança de 95% via bootstrap para AUROC, ECE e Brier."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aurocs, eces, briers = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        ece_b, _, _ = compute_ece(yt, yp, n_bins=10)
        eces.append(ece_b)
        briers.append(float(brier_score_loss(yt, yp)))
        if len(np.unique(yt)) == 2:
            aurocs.append(float(roc_auc_score(yt, yp)))

    def ci(vals: list[float]) -> tuple[float, float]:
        if not vals:
            return (np.nan, np.nan)
        arr = np.array(vals)
        return (round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4))

    return {"auroc_ci": ci(aurocs), "ece_ci": ci(eces), "brier_ci": ci(briers)}


def evaluate_all_scores(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[dict[str, Any]]]]:
    """Calcula ECE, Brier, AUROC, PR-AUC e curvas de calibração para todos os modelos, modos e scores."""
    score_cols = [
        "score_verbalized",
        "score_sc_exact",
        "score_sc_similarity",
        "score_groundedness",
        "score_fast_1call",
        "score_combined_logreg",
    ]
    rows: list[dict[str, Any]] = []
    calibration_curves: dict[str, list[dict[str, Any]]] = {}

    for (mk, mode), sub in df.groupby(["model_key", "context_mode"]):
        y_true = sub["is_correct"].to_numpy(dtype=int)
        base_acc = float(y_true.mean())
        brier_ref = base_acc * (1.0 - base_acc)
        abstained = sub["is_abstention_or_refusal"].to_numpy(dtype=bool)

        for scol in score_cols:
            if mode == "sem_contexto" and scol == "score_groundedness":
                continue
            vals = sub[scol].to_numpy(dtype=float)
            if np.isnan(vals).any():
                continue

            ece, mce, bin_table = compute_ece(y_true, vals, n_bins=10)
            brier = float(brier_score_loss(y_true, vals))
            bss = 1.0 - (brier / brier_ref) if brier_ref > 0 else 0.0
            auroc = float(roc_auc_score(y_true, vals)) if len(np.unique(y_true)) == 2 else np.nan
            pr_auc_hit = float(average_precision_score(y_true, vals))
            pr_auc_err = float(average_precision_score(1 - y_true, 1.0 - vals))
            cis = _bootstrap_metric_cis(y_true, vals, n_boot=800, seed=42)

            hits_mask = y_true == 1
            errs_mask = y_true == 0
            overconf_err_rate = float(((y_true == 0) & (~abstained) & (vals >= 0.80)).mean())

            calibration_curves[f"{mk}__{mode}__{scol}"] = bin_table
            rows.append(
                {
                    "model_key": str(mk),
                    "model_label": MODEL_SHORT_LABELS[str(mk)],
                    "context_mode": str(mode),
                    "mode_label": MODE_LABELS[str(mode)],
                    "score_col": scol,
                    "score_label": SCORE_LABELS[scol],
                    "n": int(len(sub)),
                    "base_accuracy": round(base_acc, 4),
                    "mean_confidence": round(float(vals.mean()), 4),
                    "overconfidence_signed_gap": round(float(vals.mean() - base_acc), 4),
                    "ece": round(ece, 4),
                    "ece_ci_low": cis["ece_ci"][0],
                    "ece_ci_high": cis["ece_ci"][1],
                    "mce": round(mce, 4),
                    "brier_score": round(brier, 4),
                    "brier_ci_low": cis["brier_ci"][0],
                    "brier_ci_high": cis["brier_ci"][1],
                    "brier_skill_score": round(bss, 4),
                    "auroc": round(auroc, 4),
                    "auroc_ci_low": cis["auroc_ci"][0],
                    "auroc_ci_high": cis["auroc_ci"][1],
                    "pr_auc_hit": round(pr_auc_hit, 4),
                    "pr_auc_error_detection": round(pr_auc_err, 4),
                    "mean_conf_on_hits": round(float(vals[hits_mask].mean()), 4) if hits_mask.any() else np.nan,
                    "mean_conf_on_errors": round(float(vals[errs_mask].mean()), 4) if errs_mask.any() else np.nan,
                    "overconfident_error_rate": round(overconf_err_rate, 4),
                }
            )

    metrics_df = pd.DataFrame(rows).sort_values(["context_mode", "model_key", "brier_score"]).reset_index(drop=True)
    return metrics_df, calibration_curves


def evaluate_hypotheses(df: pd.DataFrame, metrics_df: pd.DataFrame) -> dict[str, Any]:
    """Executa testes estatísticos formais (bootstrap pareado) para as hipóteses H1, H2, H3 e H4."""
    rng = np.random.default_rng(42)

    def paired_boot_diff(a: np.ndarray, b: np.ndarray, y: np.ndarray, metric_fn, n_boot: int = 1500):
        n = len(y)
        obs = metric_fn(y, a) - metric_fn(y, b)
        diffs = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            if len(np.unique(y[idx])) < 2:
                continue
            diffs.append(metric_fn(y[idx], a[idx]) - metric_fn(y[idx], b[idx]))
        arr = np.array(diffs)
        ci_lo, ci_hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        p_val = float(2.0 * min((arr <= 0).mean(), (arr >= 0).mean()))
        return round(float(obs), 4), [round(ci_lo, 4), round(ci_hi, 4)], round(min(1.0, p_val), 4)

    # H1: Autoconsistência Semântica vs Confiança Verbalizada (pooled em sem_contexto, onde há maior incerteza)
    sem = df[df["context_mode"] == "sem_contexto"]
    y_sem = sem["is_correct"].to_numpy(dtype=int)
    auroc_diff_h1, auroc_ci_h1, p_auroc_h1 = paired_boot_diff(
        sem["score_sc_similarity"].to_numpy(),
        sem["score_verbalized"].to_numpy(),
        y_sem,
        roc_auc_score,
    )
    brier_diff_h1, brier_ci_h1, p_brier_h1 = paired_boot_diff(
        sem["score_sc_similarity"].to_numpy(),
        sem["score_verbalized"].to_numpy(),
        y_sem,
        brier_score_loss,
    )

    # H2: Score Combinado (OOF) vs Melhor Sinal Isolado em todo o dataset (1.800 casos)
    y_all = df["is_correct"].to_numpy(dtype=int)
    auroc_diff_h2_sc, auroc_ci_h2_sc, p_auroc_h2_sc = paired_boot_diff(
        df["score_combined_logreg"].to_numpy(),
        df["score_sc_similarity"].to_numpy(),
        y_all,
        roc_auc_score,
    )
    brier_diff_h2_sc, brier_ci_h2_sc, p_brier_h2_sc = paired_boot_diff(
        df["score_combined_logreg"].to_numpy(),
        df["score_sc_similarity"].to_numpy(),
        y_all,
        brier_score_loss,
    )

    # H3: Degradação Sem Contexto vs Com Contexto (pareado nas mesmas 300 perguntas × 3 modelos)
    piv_acc = df.pivot(index=["model_key", "sample_id"], columns="context_mode", values="is_correct")
    acc_gain_rag = float((piv_acc["com_contexto"] - piv_acc["sem_contexto"]).mean())

    ece_sem_verb = float(
        metrics_df[
            (metrics_df["context_mode"] == "sem_contexto")
            & (metrics_df["score_col"] == "score_verbalized")
        ]["ece"].mean()
    )
    ece_com_verb = float(
        metrics_df[
            (metrics_df["context_mode"] == "com_contexto")
            & (metrics_df["score_col"] == "score_verbalized")
        ]["ece"].mean()
    )

    return {
        "H1_verbalized_vs_self_consistency": {
            "scope": "sem_contexto (n=900)",
            "auroc_gain_sc_over_verbalized": auroc_diff_h1,
            "auroc_gain_95ci": auroc_ci_h1,
            "auroc_p_value": p_auroc_h1,
            "brier_delta_sc_minus_verbalized": brier_diff_h1,
            "brier_delta_95ci": brier_ci_h1,
            "brier_p_value": p_brier_h1,
        },
        "H2_combined_vs_single_signals": {
            "scope": "all_modes (n=1800, Out-of-Fold)",
            "auroc_gain_combined_over_sc": auroc_diff_h2_sc,
            "auroc_gain_95ci": auroc_ci_h2_sc,
            "auroc_p_value": p_auroc_h2_sc,
            "brier_delta_combined_minus_sc": brier_diff_h2_sc,
            "brier_delta_95ci": brier_ci_h2_sc,
            "brier_p_value": p_brier_h2_sc,
        },
        "H3_context_and_complexity_effect": {
            "mean_accuracy_gain_with_rag_pct_pts": round(100.0 * acc_gain_rag, 2),
            "mean_verbalized_ece_without_context": round(ece_sem_verb, 4),
            "mean_verbalized_ece_with_context": round(ece_com_verb, 4),
        },
    }


def build_threshold_curves_and_costs(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[dict[str, Any]]]]:
    """
    Calcula curvas em 101 limiares (0.00..1.00) + política 100% humana (tau=1.01),
    otimizando custo mensal (100k interações) nos 3 perfis de risco e comparando 3 arquiteturas.
    """
    thresholds = [round(x, 2) for x in np.linspace(0.0, 1.0, 101)]
    curves_payload: dict[str, list[dict[str, Any]]] = {}
    opt_rows: list[dict[str, Any]] = []
    arch_rows: list[dict[str, Any]] = []

    eval_scores = [
        ("score_verbalized", "1call"),
        ("score_fast_1call", "1call"),
        ("score_sc_similarity", "4calls"),
        ("score_combined_logreg", "4calls"),
    ]

    for (mk, mode), sub in df.groupby(["model_key", "context_mode"]):
        n = len(sub)
        y_corr = sub["is_correct"].to_numpy(dtype=int)
        abstained = sub["is_abstention_or_refusal"].to_numpy(dtype=bool)
        mean_api_1 = float(sub["api_cost_1call_brl"].mean())
        mean_api_4 = float(sub["api_cost_4calls_brl"].mean())

        # Custo baseline: IA sem filtro de confiança (tudo não-abstenção é entregue direto ao cliente)
        unfiltered_err_rate = float(((y_corr == 0) & (~abstained)).mean())
        unfiltered_rev_rate = float(abstained.mean())

        for scol, api_tier in eval_scores:
            vals = sub[scol].to_numpy(dtype=float)
            unit_api = mean_api_1 if api_tier == "1call" else mean_api_4

            curve_pts: list[dict[str, Any]] = []
            for tau in thresholds:
                auto_mask = (~abstained) & (vals >= tau)
                auto_cov = float(auto_mask.mean())
                rev_rate = 1.0 - auto_cov
                auto_err_total_rate = float((auto_mask & (y_corr == 0)).mean())
                auto_hit_total_rate = float((auto_mask & (y_corr == 1)).mean())
                cond_acc = (auto_hit_total_rate / auto_cov) if auto_cov > 0 else 1.0
                cond_err = 1.0 - cond_acc

                curve_pts.append(
                    {
                        "tau": tau,
                        "coverage": round(auto_cov, 4),
                        "review_rate": round(rev_rate, 4),
                        "auto_hit_rate": round(auto_hit_total_rate, 4),
                        "auto_err_rate": round(auto_err_total_rate, 4),
                        "conditional_accuracy": round(cond_acc, 4),
                        "conditional_error_rate": round(cond_err, 4),
                        "unit_api_cost_brl": round(unit_api, 6),
                    }
                )

            curves_payload[f"{mk}__{mode}__{scol}"] = curve_pts

            # Cobertura máxima respeitando SLA de erro <= 5% entre respostas automáticas
            sla_5_pts = [
                p for p in curve_pts if p["coverage"] > 0 and p["conditional_error_rate"] <= 0.05
            ]
            max_cov_sla5 = max((p["coverage"] for p in sla_5_pts), default=0.0)
            tau_sla5 = min((p["tau"] for p in sla_5_pts if p["coverage"] == max_cov_sla5), default=1.0)

            for scen_key, scen in RISK_SCENARIOS.items():
                c_rev = float(scen["cost_review_brl"])
                c_err = float(scen["cost_error_brl"])
                vol = DEFAULT_MONTHLY_VOLUME

                cost_100_human = vol * c_rev
                cost_unfiltered_ai = vol * (
                    unfiltered_err_rate * c_err + unfiltered_rev_rate * c_rev + mean_api_1
                )

                best_cost = cost_100_human
                best_pt = {
                    "tau": 1.01,
                    "coverage": 0.0,
                    "review_rate": 1.0,
                    "auto_err_rate": 0.0,
                    "conditional_accuracy": 1.0,
                    "conditional_error_rate": 0.0,
                }

                for pt in curve_pts:
                    c_tot = vol * (
                        pt["auto_err_rate"] * c_err + pt["review_rate"] * c_rev + unit_api
                    )
                    if c_tot < best_cost:
                        best_cost = c_tot
                        best_pt = pt

                opt_rows.append(
                    {
                        "scenario_key": scen_key,
                        "scenario_label": scen["label"],
                        "cost_error_brl": c_err,
                        "cost_review_brl": c_rev,
                        "model_key": str(mk),
                        "model_label": MODEL_SHORT_LABELS[str(mk)],
                        "context_mode": str(mode),
                        "mode_label": MODE_LABELS[str(mode)],
                        "score_col": scol,
                        "score_label": SCORE_LABELS[scol],
                        "api_calls_per_query": 1 if api_tier == "1call" else 4,
                        "optimal_tau": best_pt["tau"],
                        "auto_coverage_pct": round(100.0 * best_pt["coverage"], 2),
                        "human_review_pct": round(100.0 * best_pt["review_rate"], 2),
                        "system_auto_error_pct": round(100.0 * best_pt["auto_err_rate"], 2),
                        "customer_facing_error_pct": round(100.0 * best_pt["conditional_error_rate"], 2),
                        "monthly_api_cost_brl": round(vol * unit_api if best_pt["tau"] <= 1.0 else 0.0, 2),
                        "monthly_total_cost_brl": round(best_cost, 2),
                        "baseline_100_human_brl": round(cost_100_human, 2),
                        "baseline_unfiltered_ai_brl": round(cost_unfiltered_ai, 2),
                        "savings_vs_human_brl": round(cost_100_human - best_cost, 2),
                        "savings_vs_human_pct": round(100.0 * (cost_100_human - best_cost) / cost_100_human, 2),
                        "savings_vs_unfiltered_ai_brl": round(cost_unfiltered_ai - best_cost, 2),
                        "max_coverage_at_5pct_sla_pct": round(100.0 * max_cov_sla5, 2),
                        "tau_for_5pct_sla": tau_sla5,
                    }
                )

        # Comparação das 3 Arquiteturas Operacionais (A: 1 chamada, B: 4 chamadas em 100%, C: Cascata 2 estágios)
        fast_s = sub["score_fast_1call"].to_numpy(dtype=float)
        comb_s = sub["score_combined_logreg"].to_numpy(dtype=float)
        c1_arr = sub["api_cost_1call_brl"].to_numpy(dtype=float)
        c4_arr = sub["api_cost_4calls_brl"].to_numpy(dtype=float)

        for scen_key, scen in RISK_SCENARIOS.items():
            c_rev = float(scen["cost_review_brl"])
            c_err = float(scen["cost_error_brl"])
            vol = DEFAULT_MONTHLY_VOLUME

            # A: Limiar ótimo em score_fast_1call
            best_a = min(
                (
                    (
                        vol * (float(((~abstained) & (fast_s >= t) & (y_corr == 0)).mean()) * c_err
                               + float((abstained | (fast_s < t)).mean()) * c_rev + mean_api_1),
                        t,
                        float(((~abstained) & (fast_s >= t)).mean()),
                        float(((~abstained) & (fast_s >= t) & (y_corr == 0)).mean()),
                    )
                    for t in thresholds
                ),
                key=lambda x: x[0],
            )

            # B: Limiar ótimo em score_combined_logreg (4 chamadas em 100%)
            best_b = min(
                (
                    (
                        vol * (float(((~abstained) & (comb_s >= t) & (y_corr == 0)).mean()) * c_err
                               + float((abstained | (comb_s < t)).mean()) * c_rev + mean_api_4),
                        t,
                        float(((~abstained) & (comb_s >= t)).mean()),
                        float(((~abstained) & (comb_s >= t) & (y_corr == 0)).mean()),
                    )
                    for t in thresholds
                ),
                key=lambda x: x[0],
            )

            # C: Cascata 2 estágios (t_low, t_high no Estágio 1; t_comb na zona cinzenta)
            grid_lo = np.linspace(0.20, 0.70, 11)
            grid_hi = np.linspace(0.75, 0.98, 12)
            grid_cb = np.linspace(0.50, 0.95, 19)
            best_c = (vol * c_rev, 0.5, 0.9, 0.8, 0.0, 0.0, 0.0, mean_api_1)

            for t_lo in grid_lo:
                for t_hi in grid_hi:
                    if t_hi <= t_lo:
                        continue
                    direct_human = abstained | (fast_s < t_lo)
                    direct_auto = (~abstained) & (fast_s >= t_hi)
                    gray = (~abstained) & (fast_s >= t_lo) & (fast_s < t_hi)
                    gray_frac = float(gray.mean())
                    unit_api_casc = float(np.where(gray, c4_arr, c1_arr).mean())

                    for t_cb in grid_cb:
                        auto_c = direct_auto | (gray & (comb_s >= t_cb))
                        cov_c = float(auto_c.mean())
                        err_c = float((auto_c & (y_corr == 0)).mean())
                        rev_c = 1.0 - cov_c
                        cost_c = vol * (err_c * c_err + rev_c * c_rev + unit_api_casc)
                        if cost_c < best_c[0]:
                            best_c = (cost_c, float(t_lo), float(t_hi), float(t_cb), cov_c, err_c, gray_frac, unit_api_casc)

            for arch_code, arch_name, cost_v, cov_v, err_v, api_u, extra_meta in [
                (
                    "A_1chamada",
                    "Alternativa A: Limiar Único (1 Chamada Rápida)",
                    best_a[0],
                    best_a[2],
                    best_a[3],
                    mean_api_1,
                    f"tau={best_a[1]:.2f}",
                ),
                (
                    "B_4chamadas_total",
                    "Alternativa B: Score Combinado 1+3 Chamadas (100% do tráfego)",
                    best_b[0],
                    best_b[2],
                    best_b[3],
                    mean_api_4,
                    f"tau={best_b[1]:.2f}",
                ),
                (
                    "C_cascata_2estagios",
                    "Alternativa C: Roteamento em Cascata (Autoconsistência só na Zona Cinzenta)",
                    best_c[0],
                    best_c[4],
                    best_c[5],
                    best_c[7],
                    f"tau_low={best_c[1]:.2f}, tau_high={best_c[2]:.2f}, tau_comb={best_c[3]:.2f}, gray={100*best_c[6]:.1f}%",
                ),
            ]:
                arch_rows.append(
                    {
                        "scenario_key": scen_key,
                        "scenario_label": scen["label"],
                        "model_key": str(mk),
                        "model_label": MODEL_SHORT_LABELS[str(mk)],
                        "context_mode": str(mode),
                        "architecture_code": arch_code,
                        "architecture_label": arch_name,
                        "monthly_total_cost_brl": round(cost_v, 2),
                        "monthly_api_cost_brl": round(vol * api_u, 2),
                        "auto_coverage_pct": round(100.0 * cov_v, 2),
                        "system_auto_error_pct": round(100.0 * err_v, 2),
                        "savings_vs_human_brl": round(vol * c_rev - cost_v, 2),
                        "parameters_detail": extra_meta,
                    }
                )

    opt_df = pd.DataFrame(opt_rows)
    arch_df = pd.DataFrame(arch_rows)
    return opt_df, arch_df, curves_payload


def compute_segment_failures(df: pd.DataFrame) -> pd.DataFrame:
    """Analisa onde o score falha por categoria de pergunta, faixa de contexto e resposta numérica."""
    seg_rows: list[dict[str, Any]] = []
    dimensions = [
        ("question_category", CATEGORY_LABELS),
        ("context_length_tier", {"curto": "Contexto Curto", "medio": "Contexto Médio", "longo": "Contexto Longo"}),
        ("has_numeric_answer", {True: "Com Número/Data", False: "Sem Número/Data", "True": "Com Número/Data", "False": "Sem Número/Data"}),
    ]

    for dim_col, label_map in dimensions:
        for (mode, mk, seg_val), sub in df.groupby(["context_mode", "model_key", dim_col]):
            y = sub["is_correct"].to_numpy(dtype=int)
            abst = sub["is_abstention_or_refusal"].to_numpy(dtype=bool)
            v_verb = sub["score_verbalized"].to_numpy(dtype=float)
            v_comb = sub["score_combined_logreg"].to_numpy(dtype=float)

            ece_v, _, _ = compute_ece(y, v_verb, n_bins=5)
            ece_c, _, _ = compute_ece(y, v_comb, n_bins=5)

            seg_rows.append(
                {
                    "dimension": dim_col,
                    "segment_raw": str(seg_val),
                    "segment_label": label_map.get(seg_val, label_map.get(str(seg_val), str(seg_val))),
                    "context_mode": str(mode),
                    "model_key": str(mk),
                    "model_label": MODEL_SHORT_LABELS[str(mk)],
                    "n": int(len(sub)),
                    "accuracy_pct": round(100.0 * float(y.mean()), 2),
                    "factual_error_pct": round(100.0 * float(((y == 0) & (~abst)).mean()), 2),
                    "abstention_pct": round(100.0 * float(abst.mean()), 2),
                    "mean_verbalized_conf_pct": round(100.0 * float(v_verb.mean()), 2),
                    "overconf_error_verbalized_pct": round(
                        100.0 * float(((y == 0) & (~abst) & (v_verb >= 0.80)).mean()), 2
                    ),
                    "overconf_error_combined_pct": round(
                        100.0 * float(((y == 0) & (~abst) & (v_comb >= 0.80)).mean()), 2
                    ),
                    "ece_verbalized": round(ece_v, 4),
                    "ece_combined": round(ece_c, 4),
                }
            )

    return pd.DataFrame(seg_rows)


def generate_figures(
    df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    calibration_curves: dict[str, list[dict[str, Any]]],
    curves_payload: dict[str, list[dict[str, Any]]],
    seg_df: pd.DataFrame,
    figures_dir: Path,
) -> list[str]:
    """Gera e exporta os 6 gráficos analíticos principais em alta resolução (PNG e SVG)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.02)
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.bbox"] = "tight"

    model_colors = {
        "gemini_3_1_flash_lite": "#2563EB",
        "gpt_oss_120b": "#059669",
        "qwen3_8_27b": "#D97706",
    }
    saved_files: list[str] = []

    def _save(fig: plt.Figure, stem: str) -> None:
        png_p = figures_dir / f"{stem}.png"
        svg_p = figures_dir / f"{stem}.svg"
        fig.savefig(png_p, dpi=220)
        fig.savefig(svg_p)
        plt.close(fig)
        saved_files.append(png_p.name)

    # FIG 1: Composição de Resultados (Acerto vs Erro Factual vs Abstenção) Sem Contexto vs Com Contexto
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, mode in zip(axes, ["sem_contexto", "com_contexto"]):
        sub = df[df["context_mode"] == mode]
        comp = (
            sub.groupby("model_key")["outcome_category"]
            .value_counts(normalize=True)
            .unstack(fill_value=0.0)
            .reindex(["gemini_3_1_flash_lite", "qwen3_8_27b", "gpt_oss_120b"])
        )
        for col in ["acerto", "abstencao", "erro_factual"]:
            if col not in comp.columns:
                comp[col] = 0.0
        comp = comp[["acerto", "abstencao", "erro_factual"]] * 100.0
        x = np.arange(len(comp))
        labels_x = [MODEL_SHORT_LABELS[m] for m in comp.index]

        b1 = ax.bar(x, comp["acerto"], color="#10B981", width=0.56, label="Acerto Factual")
        b2 = ax.bar(x, comp["abstencao"], bottom=comp["acerto"], color="#94A3B8", width=0.56, label="Abstenção Segura ('unknown')")
        b3 = ax.bar(
            x,
            comp["erro_factual"],
            bottom=comp["acerto"] + comp["abstencao"],
            color="#EF4444",
            width=0.56,
            label="Erro Factual / Alucinação",
        )
        for idx_x in range(len(x)):
            v_ac = comp["acerto"].iloc[idx_x]
            v_er = comp["erro_factual"].iloc[idx_x]
            v_ab = comp["abstencao"].iloc[idx_x]
            if v_ac >= 8:
                ax.text(idx_x, v_ac / 2, f"{v_ac:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
            if v_ab >= 7:
                ax.text(idx_x, v_ac + v_ab / 2, f"{v_ab:.1f}%", ha="center", va="center", color="#1E293B", fontweight="bold", fontsize=9)
            if v_er >= 5:
                ax.text(idx_x, v_ac + v_ab + v_er / 2, f"{v_er:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)

        ax.set_title(MODE_LABELS[mode], fontweight="bold", fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(labels_x, fontsize=10)
        ax.set_ylim(0, 105)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    axes[0].set_ylabel("Proporção das 300 Perguntas (%)")
    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True)
    fig.suptitle("Desempenho Base dos Modelos: Impacto do RAG na Redução de Alucinações e Abstenções", fontweight="bold", fontsize=13.5, y=1.08)
    _save(fig, "fig1_desempenho_base_modelos")

    # FIG 2: Curvas de Calibração (Sem Contexto — onde a calibragem é crítica)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), sharex=True, sharey=True)
    score_styles = [
        ("score_verbalized", "Confiança Verbalizada", "#EF4444", "--", "o"),
        ("score_sc_similarity", "Autoconsistência (N=3)", "#F59E0B", "-.", "s"),
        ("score_combined_logreg", "Score Combinado (LogReg)", "#2563EB", "-", "D"),
    ]
    for ax, mk in zip(axes, ["gemini_3_1_flash_lite", "qwen3_8_27b", "gpt_oss_120b"]):
        ax.plot([0, 1], [0, 1], color="#64748B", linestyle=":", linewidth=1.4, label="Calibração Perfeita")
        for scol, slabel, col, ls, mrk in score_styles:
            bins_list = calibration_curves.get(f"{mk}__sem_contexto__{scol}", [])
            pts = [b for b in bins_list if b["count"] >= 5 and b["mean_confidence"] is not None]
            xs = [b["mean_confidence"] for b in pts]
            ys = [b["empirical_accuracy"] for b in pts]
            ece_val = metrics_df[
                (metrics_df["model_key"] == mk)
                & (metrics_df["context_mode"] == "sem_contexto")
                & (metrics_df["score_col"] == scol)
            ]["ece"].iloc[0]
            ax.plot(xs, ys, color=col, linestyle=ls, marker=mrk, linewidth=2.0, markersize=5.5, label=f"{slabel} (ECE={ece_val:.3f})")
        ax.set_title(MODEL_SHORT_LABELS[mk], fontweight="bold", fontsize=11.5)
        ax.set_xlabel("Confiança Predita pelo Score")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.05)
        ax.legend(loc="upper left", fontsize=8.3, frameon=True)
    axes[0].set_ylabel("Taxa Real de Acerto Empírica")
    fig.suptitle("Curvas de Calibração (Modo Sem Contexto): Superconfiança Verbalizada vs. Score Calibrado", fontweight="bold", fontsize=13.5, y=1.03)
    _save(fig, "fig2_curvas_calibracao")

    # FIG 3: Comparativo de AUROC e ECE por Método de Score
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    sub_m = metrics_df[
        (metrics_df["context_mode"] == "sem_contexto")
        & (metrics_df["score_col"].isin(["score_verbalized", "score_sc_similarity", "score_combined_logreg"]))
    ].copy()
    order_models = ["Gemini 3.1 Flash Lite", "Qwen 3.8 27B", "GPT-OSS 120B"]
    hue_ord = [
        SCORE_LABELS["score_verbalized"],
        SCORE_LABELS["score_sc_similarity"],
        SCORE_LABELS["score_combined_logreg"],
    ]
    sns.barplot(
        data=sub_m,
        x="model_label",
        y="auroc",
        hue="score_label",
        order=order_models,
        hue_order=hue_ord,
        palette=["#EF4444", "#F59E0B", "#2563EB"],
        ax=axes[0],
    )
    axes[0].set_title("Poder de Discriminação (AUROC — maior é melhor)", fontweight="bold")
    axes[0].set_ylim(0.45, 1.0)
    axes[0].axhline(0.5, color="#94A3B8", linestyle=":", linewidth=1.2)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("AUROC")
    h3, l3 = axes[0].get_legend_handles_labels()
    axes[0].get_legend().remove()

    sns.barplot(
        data=sub_m,
        x="model_label",
        y="ece",
        hue="score_label",
        order=order_models,
        hue_order=hue_ord,
        palette=["#EF4444", "#F59E0B", "#2563EB"],
        ax=axes[1],
    )
    axes[1].set_title("Erro Esperado de Calibração (ECE — menor é melhor)", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("ECE (Erro Absoluto Médio Ponderado)")
    axes[1].get_legend().remove()
    fig.legend(h3, l3, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True)
    fig.suptitle("Qualidade dos Sinais de Confiança (Modo Sem Contexto — n = 300 por modelo)", fontweight="bold", fontsize=13.5, y=1.08)
    _save(fig, "fig3_auroc_ece_comparativo")

    # FIG 4: Curvas Cobertura × Acurácia das Respostas Automáticas
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    for ax, mode in zip(axes, ["sem_contexto", "com_contexto"]):
        ax.axhline(95.0, color="#DC2626", linestyle="--", linewidth=1.3, label="Meta SLA: 95% Acurácia (≤5% Erro)")
        for mk in ["gemini_3_1_flash_lite", "qwen3_8_27b", "gpt_oss_120b"]:
            pts = [
                p
                for p in curves_payload[f"{mk}__{mode}__score_combined_logreg"]
                if p["coverage"] >= 0.05
            ]
            xs = [100.0 * p["coverage"] for p in pts]
            ys = [100.0 * p["conditional_accuracy"] for p in pts]
            ax.plot(xs, ys, color=model_colors[mk], linewidth=2.3, label=f"{MODEL_SHORT_LABELS[mk]} (Score Combinado)")
        ax.set_title(MODE_LABELS[mode], fontweight="bold", fontsize=12)
        ax.set_xlabel("Cobertura Automatizada (% enviada sem revisão humana)")
        ax.set_xlim(0, 102)
        ax.set_ylim(35, 102)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter())
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax.legend(loc="lower left", fontsize=8.8, frameon=True)
    axes[0].set_ylabel("Acurácia nas Respostas Entregues Automaticamente (%)")
    fig.suptitle("Trade-off Operacional: Cobertura Automatizada × Precisão ao Cliente Final", fontweight="bold", fontsize=13.5, y=1.03)
    _save(fig, "fig4_cobertura_vs_acuracia")

    # FIG 5: Simulação Financeira de Custo Mensal × Limiar (100k chamados/mês, Cenário Base 20:1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.3))
    c_rev, c_err = 6.0, 120.0
    vol = DEFAULT_MONTHLY_VOLUME
    for ax, mode in zip(axes, ["sem_contexto", "com_contexto"]):
        ax.axhline(vol * c_rev / 1000.0, color="#64748B", linestyle=":", linewidth=1.6, label="100% Revisão Humana (R$ 600 mil)")
        for mk in ["gemini_3_1_flash_lite", "qwen3_8_27b", "gpt_oss_120b"]:
            pts = curves_payload[f"{mk}__{mode}__score_combined_logreg"]
            taus = [p["tau"] for p in pts]
            costs_k = [
                vol * (p["auto_err_rate"] * c_err + p["review_rate"] * c_rev + p["unit_api_cost_brl"]) / 1000.0
                for p in pts
            ]
            min_idx = int(np.argmin(costs_k))
            ax.plot(taus, costs_k, color=model_colors[mk], linewidth=2.2, label=f"{MODEL_SHORT_LABELS[mk]} (Ótimo τ*={taus[min_idx]:.2f}: R$ {costs_k[min_idx]:.0f} mil)")
            ax.scatter([taus[min_idx]], [costs_k[min_idx]], color=model_colors[mk], s=70, zorder=5, edgecolor="white", linewidth=1.5)
        ax.set_title(f"{MODE_LABELS[mode]} — Cenário Médio Risco (20:1)", fontweight="bold", fontsize=11.5)
        ax.set_xlabel("Limiar de Confiança (τ) para Envio Automático")
        ax.set_ylabel("Custo Operacional Total Mensal (R$ mil / 100k tickets)")
        ax.legend(loc="upper right", fontsize=8.4, frameon=True)
    fig.suptitle("Otimização Financeira de Roteamento (C_revisão = R$ 6 | C_erro = R$ 120 | 100.000 chamados/mês)", fontweight="bold", fontsize=13.2, y=1.03, parse_math=False)
    _save(fig, "fig5_custo_vs_limiar")

    # FIG 6: Heatmap de Falhas Superconfiantes por Categoria de Pergunta
    cat_sub = seg_df[
        (seg_df["dimension"] == "question_category") & (seg_df["context_mode"] == "sem_contexto")
    ].copy()
    piv_heat = cat_sub.pivot(
        index="segment_label", columns="model_label", values="overconf_error_verbalized_pct"
    )[["Gemini 3.1 Flash Lite", "Qwen 3.8 27B", "GPT-OSS 120B"]]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sns.heatmap(
        piv_heat,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        cbar_kws={"label": "% de Erros Superconfiantes (Nota ≥ 80%)"},
        ax=ax,
    )
    ax.set_title("Onde a Confiança Verbalizada Mais Falha? (% de Erros com Confiança ≥ 80% — Sem Contexto)", fontweight="bold", fontsize=12)
    ax.set_xlabel("Modelo Avaliado")
    ax.set_ylabel("Categoria da Pergunta")
    _save(fig, "fig6_falhas_por_segmento")

    return saved_files


def run_metrics_pipeline(project_root: Path) -> dict[str, Any]:
    """Executa rotulagem, regressão logística combinada, métricas, custos, figuras e payload web."""
    processed_dir = project_root / "data" / "processed"
    figures_dir = project_root / "reports" / "figures"
    assets_dir = project_root / "reports" / "assets"
    processed_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    df_labeled, audit_summary = label_and_audit_dataset(project_root)
    df_feat = enrich_operational_features(df_labeled)
    df_final, coef_report = fit_predict_combined_scores(df_feat, seed=42)

    df_final.to_parquet(processed_dir / "dataset_analise.parquet", index=False)
    df_final.to_csv(processed_dir / "dataset_analise.csv", index=False, encoding="utf-8")

    metrics_df, calibration_curves = evaluate_all_scores(df_final)
    metrics_df.to_csv(processed_dir / "metrics_summary.csv", index=False, encoding="utf-8")

    hypotheses_results = evaluate_hypotheses(df_final, metrics_df)

    opt_df, arch_df, curves_payload = build_threshold_curves_and_costs(df_final)
    opt_df.to_csv(processed_dir / "cost_optimization_summary.csv", index=False, encoding="utf-8")
    arch_df.to_csv(processed_dir / "architecture_comparison.csv", index=False, encoding="utf-8")

    seg_df = compute_segment_failures(df_final)
    seg_df.to_csv(processed_dir / "segment_analysis.csv", index=False, encoding="utf-8")

    saved_figs = generate_figures(
        df=df_final,
        metrics_df=metrics_df,
        calibration_curves=calibration_curves,
        curves_payload=curves_payload,
        seg_df=seg_df,
        figures_dir=figures_dir,
    )

    # Exemplos reais de erros superconfiantes para storytelling no Notebook e Relatório Web
    overconf_examples = (
        df_final[
            (df_final["is_factual_error"] == 1)
            & (df_final["score_verbalized"] >= 0.85)
        ]
        .sort_values(["score_verbalized", "score_combined_logreg"], ascending=[False, True])
        .head(15)[
            [
                "sample_id",
                "model_key",
                "context_mode",
                "question_category",
                "question",
                "right_answer",
                "primary_answer",
                "score_verbalized",
                "score_sc_similarity",
                "score_combined_logreg",
            ]
        ]
        .to_dict(orient="records")
    )

    web_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "default_monthly_volume": DEFAULT_MONTHLY_VOLUME,
        "usd_to_brl": USD_TO_BRL,
        "api_pricing_usd_per_1m": API_PRICING_USD_PER_1M,
        "risk_scenarios": RISK_SCENARIOS,
        "model_labels": MODEL_SHORT_LABELS,
        "mode_labels": MODE_LABELS,
        "score_labels": SCORE_LABELS,
        "category_labels": CATEGORY_LABELS,
        "labeling_audit": audit_summary,
        "logreg_models": coef_report,
        "hypotheses_tests": hypotheses_results,
        "metrics_summary": metrics_df.to_dict(orient="records"),
        "cost_optimization_summary": opt_df.to_dict(orient="records"),
        "architecture_comparison": arch_df.to_dict(orient="records"),
        "segment_analysis": seg_df.to_dict(orient="records"),
        "calibration_curves": calibration_curves,
        "threshold_curves": curves_payload,
        "overconfident_error_examples": overconf_examples,
        "figures_generated": saved_figs,
    }
    (assets_dir / "analytics_payload.json").write_text(
        json.dumps(web_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "rows": len(df_final),
        "audit_summary": audit_summary,
        "hypotheses": hypotheses_results,
        "figures": saved_figs,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    res = run_metrics_pipeline(project_root)
    print("\n=== Etapa 3 (Métricas, Custos e Figuras) Concluída ===")
    print(f"Total de linhas em dataset_analise.parquet: {res['rows']}")
    print(f"Concordância duplo-juiz: {res['audit_summary']['dual_judge_agreement_pct']}% (Kappa={res['audit_summary']['dual_judge_cohen_kappa']})")
    print("Testes de hipóteses:", json.dumps(res["hypotheses"], ensure_ascii=False, indent=2))
    print("Figuras exportadas:", res["figures"])


if __name__ == "__main__":
    main()
