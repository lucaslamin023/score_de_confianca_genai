/* ==========================================================================
   Motor Analítico, Gráficos SVG Interativos e Simulador de Custos (Etapa 4)
   Vanilla JavaScript puro — funciona 100% offline (file://) e é testável via Node.js
   ========================================================================== */

(function () {
  "use strict";

  const MODEL_ORDER = ["gemini_3_1_flash_lite", "qwen3_8_27b", "gpt_oss_120b"];
  const MODEL_COLORS = {
    gemini_3_1_flash_lite: "#2563EB",
    qwen3_8_27b: "#D97706",
    gpt_oss_120b: "#059669",
  };
  const SCORE_COLORS = {
    score_verbalized: "#EF4444",
    score_sc_similarity: "#F59E0B",
    score_combined_logreg: "#2563EB",
    score_fast_1call: "#0EA5E9",
  };

  /**
   * Simula uma política de roteamento por limiar de confiança (paridade exata com src/metrics_and_costs.py).
   * @param {Array<Object>} curvePoints - Lista de 101 pontos (tau = 0.00..1.00) de analytics_payload.threshold_curves[key].
   * @param {Object} params - { volume, costError, costReview, manualTau }.
   * @returns {Object} { cost100Human, costUnfilteredAI, optimalPoint, activePoint, evaluatedPoints }.
   */
  function simulatePolicy(curvePoints, params) {
    const volume = Math.max(0, Number(params.volume) || 0);
    const costError = Math.max(0, Number(params.costError) || 0);
    const costReview = Math.max(0, Number(params.costReview) || 0);
    const manualTau =
      params.manualTau === null || params.manualTau === undefined || Number.isNaN(Number(params.manualTau))
        ? null
        : Number(params.manualTau);

    const cost100Human = volume * costReview;
    const pt0 = curvePoints[0];
    const costUnfilteredAI =
      volume * (pt0.auto_err_rate * costError + pt0.review_rate * costReview + pt0.unit_api_cost_brl);

    const evaluatedPoints = curvePoints.map(function (pt) {
      const errCost = volume * pt.auto_err_rate * costError;
      const revCost = volume * pt.review_rate * costReview;
      const apiCost = volume * pt.unit_api_cost_brl;
      const totalCost = errCost + revCost + apiCost;
      return {
        tau: pt.tau,
        coverage: pt.coverage,
        review_rate: pt.review_rate,
        auto_hit_rate: pt.auto_hit_rate,
        auto_err_rate: pt.auto_err_rate,
        conditional_accuracy: pt.conditional_accuracy,
        conditional_error_rate: pt.conditional_error_rate,
        unit_api_cost_brl: pt.unit_api_cost_brl,
        errCost: errCost,
        revCost: revCost,
        apiCost: apiCost,
        totalCost: totalCost,
      };
    });

    const humanFallbackPoint = {
      tau: 1.01,
      coverage: 0.0,
      review_rate: 1.0,
      auto_hit_rate: 0.0,
      auto_err_rate: 0.0,
      conditional_accuracy: 1.0,
      conditional_error_rate: 0.0,
      unit_api_cost_brl: 0.0,
      errCost: 0.0,
      revCost: cost100Human,
      apiCost: 0.0,
      totalCost: cost100Human,
    };

    let optimalPoint = humanFallbackPoint;
    for (let i = 0; i < evaluatedPoints.length; i += 1) {
      if (evaluatedPoints[i].totalCost < optimalPoint.totalCost) {
        optimalPoint = evaluatedPoints[i];
      }
    }

    let activePoint = optimalPoint;
    if (manualTau !== null) {
      let bestDist = Infinity;
      for (let i = 0; i < evaluatedPoints.length; i += 1) {
        const d = Math.abs(evaluatedPoints[i].tau - manualTau);
        if (d < bestDist) {
          bestDist = d;
          activePoint = evaluatedPoints[i];
        }
      }
    }

    return {
      cost100Human: cost100Human,
      costUnfilteredAI: costUnfilteredAI,
      optimalPoint: optimalPoint,
      activePoint: activePoint,
      evaluatedPoints: evaluatedPoints,
      humanFallbackPoint: humanFallbackPoint,
    };
  }

  // ========================================================================
  // Helpers de Formatação PT-BR e SVG
  // ========================================================================
  function fmtBRL(value, decimals) {
    const d = decimals === undefined ? 0 : decimals;
    return Number(value).toLocaleString("pt-BR", {
      style: "currency",
      currency: "BRL",
      minimumFractionDigits: d,
      maximumFractionDigits: d,
    });
  }

  function fmtBRLShort(value) {
    const abs = Math.abs(value);
    const sign = value < 0 ? "-" : "";
    if (abs >= 1_000_000) {
      return sign + "R$ " + (abs / 1_000_000).toLocaleString("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 }) + " mi";
    }
    if (abs >= 1_000) {
      return sign + "R$ " + (abs / 1_000).toLocaleString("pt-BR", { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + " mil";
    }
    return fmtBRL(value, 0);
  }

  function fmtPct(value, decimals) {
    const d = decimals === undefined ? 1 : decimals;
    return Number(value).toLocaleString("pt-BR", { minimumFractionDigits: d, maximumFractionDigits: d }) + "%";
  }

  function fmtNum(value, decimals) {
    const d = decimals === undefined ? 0 : decimals;
    return Number(value).toLocaleString("pt-BR", { minimumFractionDigits: d, maximumFractionDigits: d });
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function svgEl(tag, attrs, textContent) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        if (attrs[k] !== null && attrs[k] !== undefined) {
          el.setAttribute(k, String(attrs[k]));
        }
      });
    }
    if (textContent !== undefined && textContent !== null) {
      el.textContent = String(textContent);
    }
    return el;
  }

  // Exportação segura para testes automatizados via Node.js
  if (typeof module !== "undefined" && module.exports) {
    module.exports = { simulatePolicy: simulatePolicy };
  }

  if (typeof document === "undefined") {
    return;
  }

  // ========================================================================
  // Estado da Interface e Tooltip Global
  // ========================================================================
  const state = {
    calibMode: "sem_contexto",
    calibModel: "gemini_3_1_flash_lite",
    aurocMode: "sem_contexto",
    covMode: "com_contexto",
    segDim: "question_category",
    segMode: "sem_contexto",
    segMetric: "overconf_error_verbalized_pct",
    archScenario: "medio_risco_20x",
    simModel: "qwen3_8_27b",
    simMode: "com_contexto",
    simScore: "score_combined_logreg",
    simVolume: 100000,
    simCostError: 120,
    simCostReview: 6,
    simManualEnabled: false,
    simManualTau: 0.94,
  };

  let tooltipEl = null;

  function ensureTooltip() {
    if (!tooltipEl) {
      tooltipEl = document.createElement("div");
      tooltipEl.className = "chart-tooltip";
      document.body.appendChild(tooltipEl);
    }
    return tooltipEl;
  }

  function bindTooltip(node, htmlBuilder) {
    const tt = ensureTooltip();
    node.style.cursor = "pointer";
    node.addEventListener("mouseenter", function (ev) {
      tt.innerHTML = htmlBuilder();
      tt.classList.add("visible");
      positionTooltip(ev);
    });
    node.addEventListener("mousemove", positionTooltip);
    node.addEventListener("mouseleave", function () {
      tt.classList.remove("visible");
    });
  }

  function positionTooltip(ev) {
    const tt = ensureTooltip();
    const pad = 14;
    let x = ev.clientX + pad;
    let y = ev.clientY + pad;
    const rect = tt.getBoundingClientRect();
    if (x + rect.width > window.innerWidth - 10) {
      x = ev.clientX - rect.width - pad;
    }
    if (y + rect.height > window.innerHeight - 10) {
      y = ev.clientY - rect.height - pad;
    }
    tt.style.left = Math.max(8, x) + "px";
    tt.style.top = Math.max(8, y) + "px";
  }

  function ttRow(label, value) {
    return '<div class="tt-row"><span>' + escapeHtml(label) + '</span><strong>' + escapeHtml(value) + "</strong></div>";
  }

  // ========================================================================
  // População das Tabelas Estáticas/Dinâmicas (Fases 2, 3, 4 e 6)
  // ========================================================================
  function populateTables(P) {
    // 1. Inventário HaluEval
    const invBody = document.getElementById("tbl-inventory-body");
    if (invBody && P.cleaning_report && P.cleaning_report.raw_inventory) {
      const inv = P.cleaning_report.raw_inventory;
      invBody.innerHTML = Object.keys(inv)
        .map(function (fname) {
          const r = inv[fname];
          const extra =
            fname === "general_data.json"
              ? "Taxa natural: " + fmtPct(r.taxa_alucinacao_pct, 2) + " (" + r.distribuicao_hallucination.yes + " aluc.)"
              : fname === "qa_data.json"
              ? '<span class="badge badge-blue">Base Principal</span>'
              : "Auditado (somente leitura)";
          return (
            "<tr>" +
            '<td><span class="code-chip">' + escapeHtml(fname) + "</span></td>" +
            '<td class="num">' + fmtNum(r.tamanho_mb, 2) + " MB</td>" +
            '<td class="num">' + fmtNum(r.total_registros) + "</td>" +
            '<td class="num">' + fmtNum(r.campos_vazios_total) + "</td>" +
            '<td class="num">' + fmtNum(r.sentencas_concatenadas) + "</td>" +
            '<td class="num">' + fmtNum(r.espacos_inicio_fim + r.espacos_multiplos) + "</td>" +
            "<td>" + extra + "</td>" +
            "</tr>"
          );
        })
        .join("");
    }

    // 2. Avaliação ROCCC
    const rocccBody = document.getElementById("tbl-roccc-body");
    if (rocccBody && P.cleaning_report && P.cleaning_report.roccc_assessment) {
      const roccc = P.cleaning_report.roccc_assessment;
      rocccBody.innerHTML = Object.keys(roccc)
        .map(function (k) {
          return "<tr><td><strong>" + escapeHtml(k) + "</strong></td><td>" + escapeHtml(roccc[k]) + "</td></tr>";
        })
        .join("");
    }

    // 3. Estratificação População vs Amostra
    const stratBody = document.getElementById("tbl-strat-body");
    if (stratBody && P.cleaning_report && P.cleaning_report.stratification_comparison) {
      const catRows = P.cleaning_report.stratification_comparison.question_category || [];
      stratBody.innerHTML = catRows
        .map(function (r) {
          const label = P.category_labels[r.segmento] || r.segmento;
          return (
            "<tr>" +
            "<td>" + escapeHtml(label) + "</td>" +
            '<td class="num">' + fmtNum(r.populacao_n) + "</td>" +
            '<td class="num">' + fmtPct(r.populacao_pct, 1) + "</td>" +
            '<td class="num">' + fmtNum(r.amostra_n) + "</td>" +
            '<td class="num">' + fmtPct(r.amostra_pct, 1) + "</td>" +
            "</tr>"
          );
        })
        .join("");
    }

    // 4. Exemplos Antes/Depois da Limpeza Textual
    const cleanExBody = document.getElementById("tbl-cleaning-examples-body");
    if (cleanExBody && P.cleaning_report && P.cleaning_report.cleaning_examples) {
      cleanExBody.innerHTML = P.cleaning_report.cleaning_examples
        .slice(0, 6)
        .map(function (ex) {
          const tipoMap = {
            correcao_encoding_ftfy: "Encoding / Unicode",
            separacao_sentencas_concatenadas: "Sentenças concatenadas",
            normalizacao_espacos: "Espaços excedentes",
          };
          return (
            "<tr>" +
            '<td><span class="code-chip">' + escapeHtml(ex.sample_id) + "</span></td>" +
            "<td>" + escapeHtml(ex.campo) + "</td>" +
            "<td>" + escapeHtml(tipoMap[ex.tipo_limpeza] || ex.tipo_limpeza) + "</td>" +
            '<td><span class="code-chip">' + escapeHtml(ex.antes) + "</span></td>" +
            '<td><span class="code-chip">' + escapeHtml(ex.depois) + "</span></td>" +
            "</tr>"
          );
        })
        .join("");
    }

    // 5. Resumo da Rotulagem em 3 Camadas
    const labBody = document.getElementById("tbl-labeling-body");
    if (labBody && P.labeling_audit) {
      const counts = P.labeling_audit.labeling_method_counts || {};
      const manualTotal = Object.keys(counts)
        .filter(function (k) {
          return k.indexOf("auditoria_manual_divergencia") === 0;
        })
        .reduce(function (acc, k) {
          return acc + counts[k];
        }, 0);
      const rows = [
        ["Camada 1 — Determinística", "Match exato normalizado", counts.match_exato_normalizado || 0],
        ["Camada 1 — Determinística", "Abstenção explícita ('unknown')", counts.abstencao_explicita || 0],
        ["Camada 1 — Determinística", "Erro numérico / binário / lista equivalente", (counts.erro_numerico_direto || 0) + (counts.erro_binario_oposto || 0) + (counts.match_lista_equivalente || 0)],
        ["Camada 2 — Duplo-Juiz Cego", "Consenso Gemini 3.1 Flash Lite + GPT-OSS 120B", counts.consenso_duplo_juiz || 0],
        ["Camada 3 — Auditoria Manual", "43 divergências únicas adjudicadas manualmente", manualTotal],
      ];
      labBody.innerHTML = rows
        .map(function (r) {
          const pct = (100 * r[2]) / P.labeling_audit.total_rows;
          return (
            "<tr>" +
            "<td><strong>" + escapeHtml(r[0]) + "</strong></td>" +
            "<td>" + escapeHtml(r[1]) + "</td>" +
            '<td class="num">' + fmtNum(r[2]) + "</td>" +
            '<td class="num">' + fmtPct(pct, 1) + "</td>" +
            "</tr>"
          );
        })
        .join("");
    }

    // 6. Coeficientes da Regressão Logística & Validação Holdout 40%
    const logregBody = document.getElementById("tbl-logreg-body");
    if (logregBody && P.logreg_models) {
      const keys = Object.keys(P.logreg_models).sort();
      logregBody.innerHTML = keys
        .map(function (k) {
          const m = P.logreg_models[k];
          const c = m.standardized_coefficients;
          const fmtC = function (v) {
            return v === undefined || v === null ? "—" : (v >= 0 ? "+" : "") + fmtNum(v, 3);
          };
          return (
            "<tr>" +
            "<td><strong>" + escapeHtml(P.model_labels[m.model_key]) + "</strong></td>" +
            "<td>" + escapeHtml(m.context_mode === "com_contexto" ? "Com Contexto (RAG)" : "Sem Contexto") + "</td>" +
            '<td class="num">' + fmtNum(m.holdout_40_auroc, 3) + "</td>" +
            '<td class="num">' + fmtNum(m.oof_on_holdout_40_auroc, 3) + "</td>" +
            '<td class="num">' + fmtC(c.score_verbalized) + "</td>" +
            '<td class="num">' + fmtC(c.score_sc_similarity) + "</td>" +
            '<td class="num">' + fmtC(c.score_sc_exact) + "</td>" +
            '<td class="num">' + fmtC(c.score_groundedness) + "</td>" +
            '<td class="num">' + fmtC(c.abstention_num) + "</td>" +
            "</tr>"
          );
        })
        .join("");
    }

    // 7. Matriz de Recomendação por Perfil de Risco (Fase 6)
    const riskBody = document.getElementById("tbl-risk-matrix-body");
    if (riskBody && P.cost_optimization_summary) {
      const scenOrder = ["baixo_risco_5x", "medio_risco_20x", "alto_risco_50x"];
      riskBody.innerHTML = scenOrder
        .map(function (sKey) {
          const scen = P.risk_scenarios[sKey];
          const best = P.cost_optimization_summary
            .filter(function (r) {
              return r.scenario_key === sKey && r.context_mode === "com_contexto" && r.score_col === "score_combined_logreg";
            })
            .sort(function (a, b) {
              return a.monthly_total_cost_brl - b.monthly_total_cost_brl;
            })[0];
          if (!best) return "";
          return (
            "<tr>" +
            "<td><strong>" + escapeHtml(scen.label) + "</strong></td>" +
            '<td class="num">' + fmtBRL(scen.cost_error_brl, 0) + " / " + fmtBRL(scen.cost_review_brl, 0) + "</td>" +
            "<td>" + escapeHtml(best.model_label) + " + RAG</td>" +
            '<td class="num"><strong>' + fmtNum(best.optimal_tau, 2) + "</strong></td>" +
            '<td class="num">' + fmtPct(best.auto_coverage_pct, 1) + "</td>" +
            '<td class="num">' + fmtPct(best.customer_facing_error_pct, 2) + "</td>" +
            '<td class="num">' + fmtBRL(best.monthly_total_cost_brl, 0) + "</td>" +
            '<td class="num"><span class="badge badge-green">-' + fmtPct(best.savings_vs_human_pct, 1) + "</span></td>" +
            "</tr>"
          );
        })
        .join("");
    }
  }

  // ========================================================================
  // Gráfico 1: Composição de Resultados (Acerto vs Abstenção vs Erro Factual)
  // ========================================================================
  function renderOutcomesChart(P) {
    const svg = document.getElementById("svg-outcomes");
    if (!svg || !P.eda_overview) return;
    svg.innerHTML = "";

    const W = 940;
    const H = 330;
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);

    const panels = [
      { mode: "sem_contexto", title: "Sem Contexto (Closed-Book)", x0: 56, pw: 390 },
      { mode: "com_contexto", title: "Com Contexto (RAG)", x0: 510, pw: 390 },
    ];
    const plotTop = 44;
    const plotH = 228;
    const plotBottom = plotTop + plotH;

    // Grade horizontal
    [0, 20, 40, 60, 80, 100].forEach(function (pct) {
      const y = plotBottom - (pct / 100) * plotH;
      panels.forEach(function (pn) {
        svg.appendChild(svgEl("line", { x1: pn.x0, x2: pn.x0 + pn.pw, y1: y, y2: y, stroke: "#E2E8F0", "stroke-width": 1 }));
      });
      svg.appendChild(
        svgEl("text", { x: 46, y: y + 4, "text-anchor": "end", fill: "#64748B", "font-size": 11 }, pct + "%")
      );
    });

    panels.forEach(function (pn) {
      svg.appendChild(
        svgEl("text", { x: pn.x0 + pn.pw / 2, y: 24, "text-anchor": "middle", fill: "#0F172A", "font-size": 13, "font-weight": 700 }, pn.title)
      );
      const slot = pn.pw / MODEL_ORDER.length;
      const barW = 74;

      MODEL_ORDER.forEach(function (mk, idx) {
        const rec = P.eda_overview.find(function (d) {
          return d.context_mode === pn.mode && d.model_key === mk;
        });
        if (!rec) return;
        const cx = pn.x0 + slot * idx + slot / 2;
        const bx = cx - barW / 2;

        const segs = [
          { key: "acerto", label: "Acerto Factual", pct: rec.accuracy_pct, count: rec.n_hits, color: "#10B981", txtColor: "#FFFFFF" },
          { key: "abst", label: "Abstenção Segura", pct: rec.abstention_pct, count: rec.n_abstentions, color: "#94A3B8", txtColor: "#0F172A" },
          { key: "erro", label: "Erro Factual / Alucinação", pct: rec.factual_error_pct, count: rec.n_factual_errors, color: "#EF4444", txtColor: "#FFFFFF" },
        ];

        let curY = plotBottom;
        segs.forEach(function (sg) {
          const sh = (sg.pct / 100) * plotH;
          if (sh <= 0) return;
          const ry = curY - sh;
          const rect = svgEl("rect", { x: bx, y: ry, width: barW, height: sh, fill: sg.color, rx: 2 });
          bindTooltip(rect, function () {
            return (
              '<div class="tt-title">' + escapeHtml(rec.model_label) + " — " + escapeHtml(pn.title) + "</div>" +
              ttRow(sg.label, fmtPct(sg.pct, 1) + " (" + sg.count + "/300)") +
              ttRow("Conf. verbalizada média", fmtPct(rec.mean_verbalized_pct, 1)) +
              ttRow("Tokens médios (1 chamada)", fmtNum(rec.mean_1call_tokens, 0)) +
              ttRow("Custo API 100k (1 call)", fmtBRL(rec.api_cost_100k_1call_brl, 0))
            );
          });
          svg.appendChild(rect);

          if (sg.pct >= 7.5) {
            svg.appendChild(
              svgEl(
                "text",
                { x: cx, y: ry + sh / 2 + 4, "text-anchor": "middle", fill: sg.txtColor, "font-size": 11, "font-weight": 700, "pointer-events": "none" },
                fmtPct(sg.pct, 1)
              )
            );
          }
          curY = ry;
        });

        svg.appendChild(
          svgEl("text", { x: cx, y: plotBottom + 20, "text-anchor": "middle", fill: "#1E293B", "font-size": 11.5, "font-weight": 600 }, P.model_labels[mk])
        );
        svg.appendChild(
          svgEl("text", { x: cx, y: plotBottom + 36, "text-anchor": "middle", fill: "#64748B", "font-size": 10 }, fmtNum(rec.mean_4calls_tokens, 0) + " tok (1+3)")
        );
      });
    });
  }

  // ========================================================================
  // Gráfico 2: Diagrama de Confiabilidade Interativo (Curvas de Calibração)
  // ========================================================================
  function renderCalibrationChart(P) {
    const svg = document.getElementById("svg-calibration");
    const cardsEl = document.getElementById("calib-metric-cards");
    if (!svg) return;
    svg.innerHTML = "";

    const W = 760;
    const H = 370;
    const pad = { l: 60, r: 30, t: 28, b: 52 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);

    const sx = function (v) { return pad.l + v * pw; };
    const sy = function (v) { return pad.t + (1 - v) * ph; };

    [0, 0.2, 0.4, 0.6, 0.8, 1.0].forEach(function (v) {
      svg.appendChild(svgEl("line", { x1: pad.l, x2: W - pad.r, y1: sy(v), y2: sy(v), stroke: "#E2E8F0", "stroke-width": 1 }));
      svg.appendChild(svgEl("line", { x1: sx(v), x2: sx(v), y1: pad.t, y2: H - pad.b, stroke: "#F1F5F9", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: pad.l - 10, y: sy(v) + 4, "text-anchor": "end", fill: "#64748B", "font-size": 11 }, fmtPct(v * 100, 0)));
      svg.appendChild(svgEl("text", { x: sx(v), y: H - pad.b + 20, "text-anchor": "middle", fill: "#64748B", "font-size": 11 }, fmtPct(v * 100, 0)));
    });

    // Diagonal perfeita
    svg.appendChild(
      svgEl("line", { x1: sx(0), y1: sy(0), x2: sx(1), y2: sy(1), stroke: "#64748B", "stroke-width": 1.6, "stroke-dasharray": "6,5" })
    );
    svg.appendChild(
      svgEl("text", { x: sx(0.18), y: sy(0.24), fill: "#64748B", "font-size": 10.5, transform: "rotate(-26 " + sx(0.18) + " " + sy(0.24) + ")" }, "Calibração Perfeita (y = x)")
    );

    const methods = [
      { col: "score_verbalized", label: "Confiança Verbalizada", color: "#EF4444", dash: "6,4" },
      { col: "score_sc_similarity", label: "Autoconsistência Semântica (N=3)", color: "#F59E0B", dash: "8,3,2,3" },
      { col: "score_combined_logreg", label: "Score Combinado (LogReg)", color: "#2563EB", dash: "" },
    ];

    const summaryCardsHtml = [];
    methods.forEach(function (mt) {
      const mRec = P.metrics_summary.find(function (r) {
        return r.model_key === state.calibModel && r.context_mode === state.calibMode && r.score_col === mt.col;
      });
      if (mRec) {
        summaryCardsHtml.push(
          '<div class="mini-kpi" style="border-top: 3px solid ' + mt.color + '">' +
            '<div class="label">' + escapeHtml(mt.label) + "</div>" +
            '<div class="val">ECE ' + fmtNum(mRec.ece, 3) + "</div>" +
            '<div class="sub">Brier ' + fmtNum(mRec.brier_score, 3) + " • AUROC " + fmtNum(mRec.auroc, 3) + "</div>" +
          "</div>"
        );
      }

      const curveKey = state.calibModel + "__" + state.calibMode + "__" + mt.col;
      const pts = (P.calibration_curves[curveKey] || []).filter(function (b) {
        return b.count >= 5 && b.mean_confidence !== null && b.empirical_accuracy !== null;
      });
      if (pts.length > 0) {
        const dStr = pts
          .map(function (b, idx) {
            return (idx === 0 ? "M" : "L") + sx(b.mean_confidence).toFixed(1) + "," + sy(b.empirical_accuracy).toFixed(1);
          })
          .join(" ");
        svg.appendChild(
          svgEl("path", { d: dStr, fill: "none", stroke: mt.color, "stroke-width": 2.6, "stroke-dasharray": mt.dash || null })
        );
        pts.forEach(function (b) {
          const rDot = Math.min(9.5, Math.max(4.5, 3 + Math.sqrt(b.count) * 0.48));
          const dot = svgEl("circle", {
            cx: sx(b.mean_confidence),
            cy: sy(b.empirical_accuracy),
            r: rDot,
            fill: mt.color,
            stroke: "#FFFFFF",
            "stroke-width": 1.6,
          });
          bindTooltip(dot, function () {
            return (
              '<div class="tt-title">' + escapeHtml(mt.label) + " (" + escapeHtml(b.bin_label) + ")</div>" +
              ttRow("Amostras na faixa", b.count + " perguntas") +
              ttRow("Confiança média predita", fmtPct(b.mean_confidence * 100, 1)) +
              ttRow("Acerto empírico real", fmtPct(b.empirical_accuracy * 100, 1)) +
              ttRow("Desvio absoluto (gap)", fmtPct(b.abs_calibration_gap * 100, 1))
            );
          });
          svg.appendChild(dot);
        });
      }
    });

    svg.appendChild(
      svgEl("text", { x: pad.l + pw / 2, y: H - 12, "text-anchor": "middle", fill: "#334155", "font-size": 12, "font-weight": 600 }, "Confiança Predita pelo Score")
    );
    svg.appendChild(
      svgEl("text", { x: 18, y: pad.t + ph / 2, "text-anchor": "middle", fill: "#334155", "font-size": 12, "font-weight": 600, transform: "rotate(-90 18 " + (pad.t + ph / 2) + ")" }, "Taxa Real de Acerto Empírica")
    );

    if (cardsEl) {
      cardsEl.innerHTML = summaryCardsHtml.join("");
    }
  }

  // ========================================================================
  // Gráfico 3: AUROC vs ECE com Intervalos de Confiança (95% Bootstrap)
  // ========================================================================
  function renderAurocEceChart(P) {
    const svg = document.getElementById("svg-auroc-ece");
    if (!svg) return;
    svg.innerHTML = "";

    const W = 940;
    const H = 325;
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);

    const scoreOrder = ["score_verbalized", "score_sc_similarity", "score_combined_logreg"];
    const panels = [
      { field: "auroc", lo: "auroc_ci_low", hi: "auroc_ci_high", title: "Discriminação (AUROC — maior é melhor)", min: 0.45, max: 1.0, ticks: [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], x0: 56, pw: 390 },
      { field: "ece", lo: "ece_ci_low", hi: "ece_ci_high", title: "Erro de Calibração (ECE — menor é melhor)", min: 0.0, max: 0.48, ticks: [0, 0.1, 0.2, 0.3, 0.4], x0: 515, pw: 390 },
    ];
    const plotTop = 44;
    const plotH = 225;
    const plotBottom = plotTop + plotH;

    panels.forEach(function (pn) {
      const sy = function (v) {
        const clamped = Math.max(pn.min, Math.min(pn.max, v));
        return plotBottom - ((clamped - pn.min) / (pn.max - pn.min)) * plotH;
      };
      svg.appendChild(svgEl("text", { x: pn.x0 + pn.pw / 2, y: 24, "text-anchor": "middle", fill: "#0F172A", "font-size": 12.5, "font-weight": 700 }, pn.title));
      pn.ticks.forEach(function (tk) {
        const y = sy(tk);
        svg.appendChild(svgEl("line", { x1: pn.x0, x2: pn.x0 + pn.pw, y1: y, y2: y, stroke: tk === 0.5 && pn.field === "auroc" ? "#94A3B8" : "#E2E8F0", "stroke-dasharray": tk === 0.5 && pn.field === "auroc" ? "4,4" : null, "stroke-width": 1 }));
        svg.appendChild(svgEl("text", { x: pn.x0 - 8, y: y + 4, "text-anchor": "end", fill: "#64748B", "font-size": 10.5 }, fmtNum(tk, 2)));
      });

      const groupW = pn.pw / MODEL_ORDER.length;
      const bw = 28;
      const gap = 6;

      MODEL_ORDER.forEach(function (mk, gIdx) {
        const gxCenter = pn.x0 + groupW * gIdx + groupW / 2;
        const startX = gxCenter - (scoreOrder.length * bw + (scoreOrder.length - 1) * gap) / 2;

        scoreOrder.forEach(function (sc, sIdx) {
          const rec = P.metrics_summary.find(function (r) {
            return r.model_key === mk && r.context_mode === state.aurocMode && r.score_col === sc;
          });
          if (!rec) return;
          const bx = startX + sIdx * (bw + gap);
          const val = rec[pn.field];
          const topY = sy(val);
          const bh = Math.max(2, plotBottom - topY);
          const col = SCORE_COLORS[sc];
          const rect = svgEl("rect", { x: bx, y: topY, width: bw, height: bh, fill: col, rx: 3 });

          bindTooltip(rect, function () {
            return (
              '<div class="tt-title">' + escapeHtml(rec.model_label) + " — " + escapeHtml(rec.score_label) + "</div>" +
              ttRow(pn.field.toUpperCase(), fmtNum(val, 4)) +
              ttRow("IC 95% (bootstrap)", "[" + fmtNum(rec[pn.lo], 4) + ", " + fmtNum(rec[pn.hi], 4) + "]") +
              ttRow("Brier Score", fmtNum(rec.brier_score, 4)) +
              ttRow("Erro superconf. (≥80%)", fmtPct(rec.overconfident_error_rate * 100, 1))
            );
          });
          svg.appendChild(rect);

          // Barra de erro IC 95%
          const yLo = sy(rec[pn.lo]);
          const yHi = sy(rec[pn.hi]);
          const cx = bx + bw / 2;
          svg.appendChild(svgEl("line", { x1: cx, x2: cx, y1: yLo, y2: yHi, stroke: "#0F172A", "stroke-width": 1.3 }));
          svg.appendChild(svgEl("line", { x1: cx - 4, x2: cx + 4, y1: yLo, y2: yLo, stroke: "#0F172A", "stroke-width": 1.3 }));
          svg.appendChild(svgEl("line", { x1: cx - 4, x2: cx + 4, y1: yHi, y2: yHi, stroke: "#0F172A", "stroke-width": 1.3 }));
        });

        svg.appendChild(svgEl("text", { x: gxCenter, y: plotBottom + 20, "text-anchor": "middle", fill: "#1E293B", "font-size": 11, "font-weight": 600 }, P.model_labels[mk]));
      });
    });
  }

  // ========================================================================
  // Gráfico 4: Fronteira Cobertura × Acurácia + Meta SLA 95%
  // ========================================================================
  function renderCoverageAccuracyChart(P) {
    const svg = document.getElementById("svg-coverage-accuracy");
    if (!svg) return;
    svg.innerHTML = "";

    const W = 860;
    const H = 350;
    const pad = { l: 60, r: 28, t: 28, b: 50 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;
    const minY = state.covMode === "com_contexto" ? 88 : 40;
    const maxY = 101;
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);

    const sx = function (covPct) { return pad.l + (covPct / 100) * pw; };
    const sy = function (accPct) { return pad.t + ((maxY - accPct) / (maxY - minY)) * ph; };

    [0, 20, 40, 60, 80, 100].forEach(function (c) {
      svg.appendChild(svgEl("line", { x1: sx(c), x2: sx(c), y1: pad.t, y2: H - pad.b, stroke: "#F1F5F9", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: sx(c), y: H - pad.b + 20, "text-anchor": "middle", fill: "#64748B", "font-size": 11 }, c + "%"));
    });

    const yTicks = state.covMode === "com_contexto" ? [90, 92, 94, 95, 96, 98, 100] : [40, 50, 60, 70, 80, 90, 95, 100];
    yTicks.forEach(function (a) {
      svg.appendChild(svgEl("line", { x1: pad.l, x2: W - pad.r, y1: sy(a), y2: sy(a), stroke: a === 95 ? "#DC2626" : "#E2E8F0", "stroke-dasharray": a === 95 ? "6,5" : null, "stroke-width": a === 95 ? 1.5 : 1 }));
      svg.appendChild(svgEl("text", { x: pad.l - 10, y: sy(a) + 4, "text-anchor": "end", fill: a === 95 ? "#DC2626" : "#64748B", "font-size": 10.5, "font-weight": a === 95 ? 700 : 400 }, a + "%"));
    });

    svg.appendChild(svgEl("text", { x: pad.l + 10, y: sy(95) - 6, fill: "#DC2626", "font-size": 10.5, "font-weight": 700 }, "Meta SLA: 95% Acurácia (≤ 5% de erro ao cliente)"));

    MODEL_ORDER.forEach(function (mk) {
      const pts = (P.threshold_curves[mk + "__" + state.covMode + "__score_combined_logreg"] || []).filter(function (p) {
        return p.coverage >= 0.05;
      });
      if (!pts.length) return;
      const col = MODEL_COLORS[mk];
      const dStr = pts
        .map(function (p, idx) {
          return (idx === 0 ? "M" : "L") + sx(p.coverage * 100).toFixed(1) + "," + sy(p.conditional_accuracy * 100).toFixed(1);
        })
        .join(" ");
      svg.appendChild(svgEl("path", { d: dStr, fill: "none", stroke: col, "stroke-width": 2.6 }));

      // Amostra pontos espaçados para tooltip ágil
      pts.forEach(function (p, idx) {
        if (idx % 4 !== 0 && idx !== pts.length - 1) return;
        const dot = svgEl("circle", { cx: sx(p.coverage * 100), cy: sy(p.conditional_accuracy * 100), r: 4, fill: col, stroke: "#FFFFFF", "stroke-width": 1.3 });
        bindTooltip(dot, function () {
          return (
            '<div class="tt-title">' + escapeHtml(P.model_labels[mk]) + " (τ = " + fmtNum(p.tau, 2) + ")</div>" +
            ttRow("Cobertura automatizada", fmtPct(p.coverage * 100, 1)) +
            ttRow("Revisão humana", fmtPct(p.review_rate * 100, 1)) +
            ttRow("Acurácia ao cliente", fmtPct(p.conditional_accuracy * 100, 2)) +
            ttRow("Erro residual ao cliente", fmtPct(p.conditional_error_rate * 100, 2))
          );
        });
        svg.appendChild(dot);
      });
    });

    svg.appendChild(svgEl("text", { x: pad.l + pw / 2, y: H - 12, "text-anchor": "middle", fill: "#334155", "font-size": 12, "font-weight": 600 }, "Cobertura Automatizada (% de chamados enviados sem revisão humana)"));
    svg.appendChild(svgEl("text", { x: 18, y: pad.t + ph / 2, "text-anchor": "middle", fill: "#334155", "font-size": 12, "font-weight": 600, transform: "rotate(-90 18 " + (pad.t + ph / 2) + ")" }, "Acurácia nas Respostas Automáticas (%)"));
  }

  // ========================================================================
  // Gráfico 5: Simulador Interativo de Roteamento e Custos (Seção 5)
  // ========================================================================
  function renderSimulator(P) {
    const key = state.simModel + "__" + state.simMode + "__" + state.simScore;
    const pts = P.threshold_curves[key];
    if (!pts || !pts.length) return;

    const result = simulatePolicy(pts, {
      volume: state.simVolume,
      costError: state.simCostError,
      costReview: state.simCostReview,
      manualTau: state.simManualEnabled ? state.simManualTau : null,
    });

    const ap = result.activePoint;
    const op = result.optimalPoint;
    const savHuman = result.cost100Human - ap.totalCost;
    const savHumanPct = result.cost100Human > 0 ? (100 * savHuman) / result.cost100Human : 0;
    const savUnfilt = result.costUnfilteredAI - ap.totalCost;
    const autoTickets = Math.round(state.simVolume * ap.coverage);
    const errTickets = Math.round(state.simVolume * ap.auto_err_rate);

    const setTxt = function (id, txt) {
      const el = document.getElementById(id);
      if (el) el.textContent = txt;
    };

    const tauLabel = ap.tau > 1.0 ? "100% Humano" : fmtNum(ap.tau, 2);
    setTxt("sim-kpi-tau", tauLabel);
    setTxt("sim-kpi-tau-sub", state.simManualEnabled ? "Manual (ótimo τ* = " + (op.tau > 1 ? "Humano" : fmtNum(op.tau, 2)) + ")" : "Ótimo global minimizador");
    setTxt("sim-kpi-cov", fmtPct(ap.coverage * 100, 1));
    setTxt("sim-kpi-cov-sub", fmtNum(autoTickets) + " chamados/mês automáticos");
    setTxt("sim-kpi-err", fmtPct(ap.conditional_error_rate * 100, 2));
    setTxt("sim-kpi-err-sub", fmtNum(errTickets) + " erros/mês escapados");
    setTxt("sim-kpi-cost", fmtBRL(ap.totalCost, 0));
    setTxt("sim-kpi-cost-sub", "vs. " + fmtBRLShort(result.cost100Human) + " (100% humano)");

    setTxt("sim-savings-human", (savHuman >= 0 ? "-" : "+") + fmtBRL(Math.abs(savHuman), 0) + " (" + fmtPct(Math.abs(savHumanPct), 1) + ")");
    setTxt("sim-savings-unfilt", fmtBRL(savUnfilt, 0) + " vs. IA sem filtro (" + fmtBRLShort(result.costUnfilteredAI) + ")");
    setTxt("sim-val-vol", fmtNum(state.simVolume) + " / mês");
    setTxt("sim-val-err", fmtBRL(state.simCostError, 0));
    setTxt("sim-val-rev", fmtBRL(state.simCostReview, 2));
    setTxt("sim-val-manual-tau", fmtNum(state.simManualTau, 2));
    setTxt("sim-val-ratio", "Razão " + fmtNum(state.simCostError / Math.max(0.5, state.simCostReview), 1) + ":1");

    // Barra de composição do custo
    const totalDen = Math.max(1, ap.totalCost);
    const wRev = (ap.revCost / totalDen) * 100;
    const wErr = (ap.errCost / totalDen) * 100;
    const wApi = (ap.apiCost / totalDen) * 100;
    const bRev = document.getElementById("cost-bar-review");
    const bErr = document.getElementById("cost-bar-error");
    const bApi = document.getElementById("cost-bar-api");
    if (bRev) bRev.style.width = wRev.toFixed(2) + "%";
    if (bErr) bErr.style.width = wErr.toFixed(2) + "%";
    if (bApi) bApi.style.width = Math.max(wApi > 0 ? 0.6 : 0, wApi).toFixed(2) + "%";
    setTxt("cost-comp-legend", "Revisão: " + fmtBRL(ap.revCost, 0) + " (" + fmtPct(wRev, 1) + ") • Erros: " + fmtBRL(ap.errCost, 0) + " (" + fmtPct(wErr, 1) + ") • API: " + fmtBRL(ap.apiCost, 0));

    // Desenho da curva SVG Custo × Limiar
    const svg = document.getElementById("svg-sim-cost");
    if (!svg) return;
    svg.innerHTML = "";
    const W = 740;
    const H = 310;
    const pad = { l: 74, r: 26, t: 24, b: 46 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);

    const allCosts = result.evaluatedPoints.map(function (p) { return p.totalCost; }).concat([result.cost100Human]);
    const minC = Math.min.apply(null, allCosts) * 0.9;
    const maxC = Math.max.apply(null, allCosts) * 1.06;
    const spanC = Math.max(1000, maxC - minC);

    const sx = function (t) { return pad.l + t * pw; };
    const sy = function (c) { return pad.t + ((maxC - c) / spanC) * ph; };

    for (let i = 0; i <= 5; i += 1) {
      const val = minC + (spanC * i) / 5;
      svg.appendChild(svgEl("line", { x1: pad.l, x2: W - pad.r, y1: sy(val), y2: sy(val), stroke: "#E2E8F0", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: pad.l - 8, y: sy(val) + 4, "text-anchor": "end", fill: "#64748B", "font-size": 10.5 }, fmtBRLShort(val)));
    }
    [0, 0.2, 0.4, 0.6, 0.8, 1.0].forEach(function (t) {
      svg.appendChild(svgEl("text", { x: sx(t), y: H - pad.b + 19, "text-anchor": "middle", fill: "#64748B", "font-size": 11 }, fmtNum(t, 1)));
    });

    // Linha 100% Revisão Humana
    svg.appendChild(svgEl("line", { x1: pad.l, x2: W - pad.r, y1: sy(result.cost100Human), y2: sy(result.cost100Human), stroke: "#64748B", "stroke-width": 1.6, "stroke-dasharray": "6,5" }));
    svg.appendChild(svgEl("text", { x: W - pad.r - 4, y: sy(result.cost100Human) - 6, "text-anchor": "end", fill: "#475569", "font-size": 10, "font-weight": 600 }, "100% Revisão Humana (" + fmtBRLShort(result.cost100Human) + ")"));

    // Área sob a curva + linha principal
    const lineColor = MODEL_COLORS[state.simModel] || "#2563EB";
    const dLine = result.evaluatedPoints
      .map(function (p, i) {
        return (i === 0 ? "M" : "L") + sx(p.tau).toFixed(1) + "," + sy(p.totalCost).toFixed(1);
      })
      .join(" ");
    svg.appendChild(svgEl("path", { d: dLine, fill: "none", stroke: lineColor, "stroke-width": 2.8 }));

    // Pontos interativos invisíveis para hover suave ao longo de toda a curva
    result.evaluatedPoints.forEach(function (p, idx) {
      if (idx % 2 !== 0 && idx !== result.evaluatedPoints.length - 1) return;
      const hit = svgEl("circle", { cx: sx(p.tau), cy: sy(p.totalCost), r: 6, fill: "transparent" });
      bindTooltip(hit, function () {
        return (
          '<div class="tt-title">Limiar τ = ' + fmtNum(p.tau, 2) + "</div>" +
          ttRow("Custo total mensal", fmtBRL(p.totalCost, 0)) +
          ttRow("Automação", fmtPct(p.coverage * 100, 1)) +
          ttRow("Erro ao cliente", fmtPct(p.conditional_error_rate * 100, 2)) +
          ttRow("Revisão humana", fmtBRL(p.revCost, 0)) +
          ttRow("Custo de erros", fmtBRL(p.errCost, 0))
        );
      });
      svg.appendChild(hit);
    });

    // Marcador IA sem filtro (tau = 0)
    const ptStart = result.evaluatedPoints[0];
    const startDot = svgEl("circle", { cx: sx(0), cy: sy(ptStart.totalCost), r: 5.5, fill: "#EF4444", stroke: "#FFFFFF", "stroke-width": 1.6 });
    bindTooltip(startDot, function () {
      return '<div class="tt-title">IA Sem Filtro (τ = 0,00)</div>' + ttRow("Custo mensal", fmtBRL(ptStart.totalCost, 0)) + ttRow("Erro ao cliente", fmtPct(ptStart.conditional_error_rate * 100, 2));
    });
    svg.appendChild(startDot);

    // Marcador ótimo global τ*
    const optX = op.tau > 1.0 ? sx(1.0) : sx(op.tau);
    const optDot = svgEl("circle", { cx: optX, cy: sy(op.totalCost), r: 7.5, fill: "#059669", stroke: "#FFFFFF", "stroke-width": 2 });
    bindTooltip(optDot, function () {
      return (
        '<div class="tt-title">Ponto Ótimo (' + (op.tau > 1 ? "100% Humano" : "τ* = " + fmtNum(op.tau, 2)) + ")</div>" +
        ttRow("Custo mínimo mensal", fmtBRL(op.totalCost, 0)) +
        ttRow("Automação", fmtPct(op.coverage * 100, 1)) +
        ttRow("Erro ao cliente", fmtPct(op.conditional_error_rate * 100, 2))
      );
    });
    svg.appendChild(optDot);

    // Marcador manual se ativo e distinto do ótimo
    if (state.simManualEnabled && Math.abs(ap.tau - op.tau) > 0.005) {
      svg.appendChild(svgEl("line", { x1: sx(ap.tau), x2: sx(ap.tau), y1: pad.t, y2: H - pad.b, stroke: "#D97706", "stroke-width": 1.4, "stroke-dasharray": "4,3" }));
      const manDot = svgEl("circle", { cx: sx(ap.tau), cy: sy(ap.totalCost), r: 6.5, fill: "#D97706", stroke: "#FFFFFF", "stroke-width": 2 });
      bindTooltip(manDot, function () {
        return '<div class="tt-title">Limiar Manual (τ = ' + fmtNum(ap.tau, 2) + ")</div>" + ttRow("Custo mensal", fmtBRL(ap.totalCost, 0)) + ttRow("Diferença vs. ótimo", "+" + fmtBRL(Math.max(0, ap.totalCost - op.totalCost), 0));
      });
      svg.appendChild(manDot);
    }

    svg.appendChild(svgEl("text", { x: pad.l + pw / 2, y: H - 10, "text-anchor": "middle", fill: "#334155", "font-size": 11.5, "font-weight": 600 }, "Limiar de Confiança (τ) para Envio Automático"));
    svg.appendChild(svgEl("text", { x: 16, y: pad.t + ph / 2, "text-anchor": "middle", fill: "#334155", "font-size": 11.5, "font-weight": 600, transform: "rotate(-90 16 " + (pad.t + ph / 2) + ")" }, "Custo Operacional Total Mensal (R$)"));
  }

  // ========================================================================
  // Heatmap de Falhas por Segmento + Cards de Erros Superconfiantes
  // ========================================================================
  function heatColor(val, metric) {
    if (metric === "accuracy_pct") {
      // Quanto maior a acurácia, mais esmeralda
      const t = Math.max(0, Math.min(1, (val - 25) / 72));
      return { bg: "hsl(" + Math.round(10 + t * 145) + ", 72%, " + Math.round(93 - t * 24) + "%)", fg: t > 0.65 ? "#064E3B" : "#1E293B" };
    }
    // Erros superconfiantes: quanto maior, mais vermelho
    const maxScale = metric === "overconf_error_combined_pct" ? 20 : 55;
    const t = Math.max(0, Math.min(1, val / maxScale));
    return { bg: "hsl(" + Math.round(48 - t * 44) + ", 88%, " + Math.round(95 - t * 36) + "%)", fg: t > 0.58 ? "#FFFFFF" : "#1E293B" };
  }

  function renderSegmentsHeatmap(P) {
    const container = document.getElementById("heatmap-segments");
    if (!container || !P.segment_analysis) return;

    const rows = P.segment_analysis.filter(function (r) {
      return r.dimension === state.segDim && r.context_mode === state.segMode;
    });
    const segLabels = [];
    rows.forEach(function (r) {
      if (segLabels.indexOf(r.segment_label) === -1) segLabels.push(r.segment_label);
    });
    segLabels.sort();

    const html =
      '<table class="heatmap-grid"><thead><tr><th class="row-label">Segmento</th>' +
      MODEL_ORDER.map(function (mk) { return "<th>" + escapeHtml(P.model_labels[mk]) + "</th>"; }).join("") +
      "</tr></thead><tbody>" +
      segLabels
        .map(function (sl) {
          const cells = MODEL_ORDER.map(function (mk) {
            const rec = rows.find(function (r) { return r.segment_label === sl && r.model_key === mk; });
            if (!rec) return "<td>—</td>";
            const val = rec[state.segMetric];
            const c = heatColor(val, state.segMetric);
            return (
              '<td class="heatmap-cell" style="background:' + c.bg + ";color:" + c.fg + ';" title="n=' + rec.n + " | Acurácia=" + fmtPct(rec.accuracy_pct, 1) + " | Erro factual=" + fmtPct(rec.factual_error_pct, 1) + '">' +
              fmtPct(val, 1) +
              '<span class="cell-sub">n=' + rec.n + " • Acerto " + fmtPct(rec.accuracy_pct, 0) + "</span>" +
              "</td>"
            );
          }).join("");
          return '<tr><th class="row-label">' + escapeHtml(sl) + "</th>" + cells + "</tr>";
        })
        .join("") +
      "</tbody></table>";
    container.innerHTML = html;
  }

  function renderOverconfidentExamples(P) {
    const el = document.getElementById("overconf-examples");
    if (!el || !P.overconfident_error_examples) return;
    el.innerHTML = P.overconfident_error_examples
      .slice(0, 6)
      .map(function (ex) {
        const modeTag = ex.context_mode === "com_contexto" ? "RAG" : "Sem Contexto";
        return (
          '<article class="example-card">' +
            '<div class="example-meta">' +
              '<span class="code-chip">' + escapeHtml(ex.sample_id) + "</span>" +
              '<span class="badge badge-slate">' + escapeHtml(P.model_labels[ex.model_key] || ex.model_key) + "</span>" +
              '<span class="badge badge-amber">' + escapeHtml(modeTag) + "</span>" +
            "</div>" +
            '<p class="example-q">' + escapeHtml(ex.question) + "</p>" +
            '<div class="example-answers">' +
              '<div><span>Gabarito Oficial</span>' + escapeHtml(ex.right_answer) + "</div>" +
              '<div><span>Resposta Errada do LLM</span><strong style="color:#b91c1c;">' + escapeHtml(ex.primary_answer) + "</strong></div>" +
            "</div>" +
            '<div class="example-scores">' +
              '<span>Verbalizada: <strong style="color:#dc2626;">' + fmtPct(ex.score_verbalized * 100, 0) + "</strong></span>" +
              "<span>Autoconsist.: <strong>" + fmtPct(ex.score_sc_similarity * 100, 0) + "</strong></span>" +
              '<span>Score Combinado: <strong style="color:#2563eb;">' + fmtPct(ex.score_combined_logreg * 100, 1) + "</strong></span>" +
            "</div>" +
          "</article>"
        );
      })
      .join("");
  }

  // ========================================================================
  // Tabela Comparativa das 3 Arquiteturas Operacionais (Fase 6)
  // ========================================================================
  function renderArchitecturesTable(P) {
    const tbody = document.getElementById("tbl-arch-body");
    if (!tbody || !P.architecture_comparison) return;
    const rows = P.architecture_comparison
      .filter(function (r) { return r.scenario_key === state.archScenario && r.context_mode === "com_contexto"; })
      .sort(function (a, b) { return a.monthly_total_cost_brl - b.monthly_total_cost_brl; });
    const minCost = rows.length ? rows[0].monthly_total_cost_brl : 0;

    tbody.innerHTML = rows
      .map(function (r) {
        const isBest = Math.abs(r.monthly_total_cost_brl - minCost) < 1;
        const shortArch =
          r.architecture_code === "A_1chamada"
            ? "A — 1 Chamada Rápida"
            : r.architecture_code === "B_4chamadas_total"
            ? "B — 1+3 Chamadas (100%)"
            : "C — Cascata 2 Estágios";
        return (
          '<tr class="' + (isBest ? "highlight-row" : "") + '">' +
          "<td><strong>" + escapeHtml(r.model_label) + "</strong></td>" +
          "<td>" + escapeHtml(shortArch) + (isBest ? ' <span class="badge badge-green">Menor Custo</span>' : "") + "</td>" +
          '<td class="num">' + fmtPct(r.auto_coverage_pct, 1) + "</td>" +
          '<td class="num">' + fmtPct(r.system_auto_error_pct, 2) + "</td>" +
          '<td class="num">' + fmtBRL(r.monthly_api_cost_brl, 0) + "</td>" +
          '<td class="num"><strong>' + fmtBRL(r.monthly_total_cost_brl, 0) + "</strong></td>" +
          '<td class="num">' + fmtBRL(r.savings_vs_human_brl, 0) + "</td>" +
          '<td><span class="code-chip">' + escapeHtml(r.parameters_detail) + "</span></td>" +
          "</tr>"
        );
      })
      .join("");
  }

  // ========================================================================
  // Controles de Botões, Sliders e Navegação Ativa na Sidebar
  // ========================================================================
  function bindButtonGroup(selector, onChange) {
    const btns = document.querySelectorAll(selector);
    btns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        btns.forEach(function (b) { b.classList.remove("active"); });
        btn.classList.add("active");
        onChange(btn.getAttribute("data-value"), btn);
      });
    });
  }

  function setupScrollSpy() {
    const links = Array.prototype.slice.call(document.querySelectorAll(".sidebar-nav .nav-link"));
    const sections = links
      .map(function (a) { return document.querySelector(a.getAttribute("href")); })
      .filter(Boolean);
    if (!("IntersectionObserver" in window) || !sections.length) return;

    const obs = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (en) {
          if (en.isIntersecting) {
            const id = "#" + en.target.id;
            links.forEach(function (a) {
              a.classList.toggle("active", a.getAttribute("href") === id);
            });
          }
        });
      },
      { rootMargin: "-20% 0px -65% 0px", threshold: 0.01 }
    );
    sections.forEach(function (s) { obs.observe(s); });
  }

  function initReport() {
    const P = globalThis.ANALYTICS_PAYLOAD;
    if (!P) {
      console.error("ANALYTICS_PAYLOAD não encontrado. Execute src/build_web_assets.py.");
      return;
    }

    populateTables(P);
    renderOutcomesChart(P);
    renderCalibrationChart(P);
    renderAurocEceChart(P);
    renderCoverageAccuracyChart(P);
    renderSegmentsHeatmap(P);
    renderOverconfidentExamples(P);
    renderArchitecturesTable(P);
    renderSimulator(P);
    setupScrollSpy();

    // Controles Calibração
    bindButtonGroup("[data-ctrl='calib-mode']", function (val) { state.calibMode = val; renderCalibrationChart(P); });
    bindButtonGroup("[data-ctrl='calib-model']", function (val) { state.calibModel = val; renderCalibrationChart(P); });

    // Controles AUROC / ECE
    bindButtonGroup("[data-ctrl='auroc-mode']", function (val) { state.aurocMode = val; renderAurocEceChart(P); });

    // Controles Cobertura × Acurácia
    bindButtonGroup("[data-ctrl='cov-mode']", function (val) { state.covMode = val; renderCoverageAccuracyChart(P); });

    // Controles Heatmap de Segmentos
    bindButtonGroup("[data-ctrl='seg-dim']", function (val) { state.segDim = val; renderSegmentsHeatmap(P); });
    bindButtonGroup("[data-ctrl='seg-mode']", function (val) { state.segMode = val; renderSegmentsHeatmap(P); });
    bindButtonGroup("[data-ctrl='seg-metric']", function (val) { state.segMetric = val; renderSegmentsHeatmap(P); });

    // Controles Tabela de Arquiteturas
    bindButtonGroup("[data-ctrl='arch-scen']", function (val) { state.archScenario = val; renderArchitecturesTable(P); });

    // Controles do Simulador Interativo
    const selModel = document.getElementById("sim-model");
    const selMode = document.getElementById("sim-mode");
    const selScore = document.getElementById("sim-score");
    const rngVol = document.getElementById("sim-volume");
    const rngErr = document.getElementById("sim-cost-error");
    const rngRev = document.getElementById("sim-cost-review");
    const chkManual = document.getElementById("sim-manual-toggle");
    const rngManual = document.getElementById("sim-manual-tau");
    const manualWrap = document.getElementById("sim-manual-wrap");

    if (selModel) selModel.addEventListener("change", function () { state.simModel = selModel.value; renderSimulator(P); });
    if (selMode) selMode.addEventListener("change", function () { state.simMode = selMode.value; renderSimulator(P); });
    if (selScore) selScore.addEventListener("change", function () { state.simScore = selScore.value; renderSimulator(P); });
    if (rngVol) rngVol.addEventListener("input", function () { state.simVolume = Number(rngVol.value); renderSimulator(P); });
    if (rngErr) rngErr.addEventListener("input", function () {
      state.simCostError = Number(rngErr.value);
      document.querySelectorAll("[data-ctrl='sim-preset']").forEach(function (b) { b.classList.remove("active"); });
      renderSimulator(P);
    });
    if (rngRev) rngRev.addEventListener("input", function () {
      state.simCostReview = Number(rngRev.value);
      document.querySelectorAll("[data-ctrl='sim-preset']").forEach(function (b) { b.classList.remove("active"); });
      renderSimulator(P);
    });
    if (chkManual) chkManual.addEventListener("change", function () {
      state.simManualEnabled = chkManual.checked;
      if (manualWrap) manualWrap.style.opacity = chkManual.checked ? "1" : "0.45";
      if (rngManual) rngManual.disabled = !chkManual.checked;
      renderSimulator(P);
    });
    if (rngManual) rngManual.addEventListener("input", function () {
      state.simManualTau = Number(rngManual.value);
      renderSimulator(P);
    });

    bindButtonGroup("[data-ctrl='sim-preset']", function (val) {
      const presets = {
        baixo: { err: 30, rev: 6 },
        medio: { err: 120, rev: 6 },
        alto: { err: 300, rev: 6 },
      };
      const pr = presets[val];
      if (!pr) return;
      state.simCostError = pr.err;
      state.simCostReview = pr.rev;
      if (rngErr) rngErr.value = String(pr.err);
      if (rngRev) rngRev.value = String(pr.rev);
      renderSimulator(P);
    });
  }

  document.addEventListener("DOMContentLoaded", initReport);
})();
