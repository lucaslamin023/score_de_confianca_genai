# Quando Confiar na IA? Pontuações de Confiança e Roteamento para Revisão Humana em Aplicativos GenAI

> **Estudo de Caso - Google Data Analytics**  
> **Metodologia:** *Perguntar (Ask) → Preparar (Prepare) → Processar (Process) → Analisar (Analyze) → Compartilhar (Share) → Agir (Act)*  
> **Stack:** Python 3.13 (`uv`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `rapidfuzz`, `ftfy`, `jupyter`) + HTML5 / CSS3 / JavaScript (100% offline, sem backend)

---

## Resumo

Em modelos clássicos de classificação, a probabilidade prevista funciona como um sinal direto de confiança. Em **IA Generativa (LLMs)**, uma resposta fluente e escrita em tom seguro pode estar completamente errada - criando um risco financeiro concreto para empresas que automatizam atendimento. Neste estudo de caso, avaliei **7.200 inferências reais** geradas por **3 modelos de famílias distintas** (*Google Gemini 3.1 Flash Lite*, *Alibaba Qwen 3.8 27B* e *OpenAI GPT-OSS 120B*) em um experimento pareado **com e sem contexto RAG** sobre **300 perguntas estratificadas** do benchmark público *HaluEval*. Após limpeza documentada, rotulagem cega com duplo-juiz ($\kappa = 0,7223$) e adjudicação manual de 100% das 43 divergências, calibrei um **Score Combinado** (Regressão Logística *Out-of-Fold* sem vazamento de dados) que reduz o erro de calibração (ECE) em até **96%** e viabiliza uma política financeira de roteamento capaz de **automatizar 84,7% a 92,0% dos chamados com erro residual $\le 2,0\%$**, gerando **51,3% a 52,0% de economia mensal** frente à operação 100% humana (R\$ 288,0–292,5 mil vs. R\$ 600,0 mil/mês para 100.000 chamados).

---

## Síntese pelas 6 Fases do Processo Analítico

### 1. Introdução e Problema de Negócio
* **Cenário:** Consultoria de BI contratada pela empresa fictícia **NexaDesk** (operação de **100.000 chamados/mês**, custo de revisão humana $C_{\text{revisão}} = \text{R\$ } 6,00$, baseline 100% humano de **R\$ 600.000/mês**).
* **Tarefa de Negócio (*Business Task*):** Criar, validar e calibrar uma pontuação de confiança que maximize a automação de respostas GenAI mantendo a taxa de erro dentro de um limite aceitável e minimizando o custo operacional total:
  $$\text{Custo Total}(\tau) = N_{\text{auto, erro}}(\tau) \cdot C_{\text{erro}} + N_{\text{revisão}}(\tau) \cdot C_{\text{revisão}} + N_{\text{total}} \cdot C_{\text{API}}$$
* **Hipóteses testadas:**
  * **H1 - Confirmada ($p < 0,0001$):** No modo *Sem Contexto*, a autoconsistência semântica ($N=3$) supera a confiança verbalizada em **+0,0585 de AUROC** (IC 95%: `[0,0312; 0,0876]`) e reduz o Brier Score em **-0,0759** (IC 95%: `[-0,0935; -0,0585]`).
  * **H2 - Confirmada ($p < 0,0001$):** O **Score Combinado** (Regressão Logística *Out-of-Fold*) supera a autoconsistência isolada em **+0,0525 de AUROC** (IC 95%: `[0,0389; 0,0668]`) e **-0,0278 no Brier Score** (IC 95%: `[-0,0356; -0,0196]`).
  * **H3 - Confirmada:** Sem contexto RAG, a acurácia média cai **48,22 p.p.** e o ECE médio da confiança verbalizada salta de **0,0462** (RAG) para **0,2806** (sem contexto), chegando a **45,6%–54,4% de erros superconfiantes** em perguntas temporais/numéricas.
  * **H4 - Confirmada:** O modelo intermediário **`Qwen 3.8 27B` + RAG + Score Combinado** (**R\$ 292,5 mil/mês**, ou **R\$ 288,0 mil/mês** em cascata) custa **63,6% menos** que o modelo maior **`GPT-OSS 120B` + RAG sem filtro** (**R\$ 804,1 mil/mês**).

### 2. Fontes de Dados e ROCCC
* **Fonte:** Benchmark público **HaluEval** (*Li et al., EMNLP 2023*, licença MIT) - **34.507 registros** auditados nos 4 arquivos brutos (`qa_data.json`, `dialogue_data.json`, `summarization_data.json`, `general_data.json`), mantidos em modo somente leitura em `HaluEval/`.
* **Avaliação ROCCC:** *Reliable* (revisado por pares), *Original* (RUCAIBox), *Comprehensive* (4 tarefas, múltiplas categorias), *Current* (fatos enciclopédicos estáveis até 2023) e *Cited* (licença MIT e rastreabilidade via `sample_id`).
* **Amostragem Estratificada:** **300 perguntas** de `qa_data.json` distribuídas proporcionalmente em 15 estratos (`5 categorias × 3 faixas de contexto`, `seed=42`, com **10 perguntas piloto**), avaliadas em desenho pareado: **`sem_contexto`** (*Closed-Book*) e **`com_contexto`** (*RAG*).
* **Auditoria empírica de `logprobs`:** Os 3 endpoints gratuitos testados (*Google AI Studio* e *Groq*) retornaram `HTTP 400` para `logprobs` - confirmando a importância de pipelines agnósticos a `logprobs`.

### 3. Limpeza e Rotulagem Auditada
* **Limpeza textual (`src/data_prep.py`):**
  * **7.110** registros tiveram sentenças concatenadas reparadas em `knowledge` (regex com *lookarounds* que preservam siglas como `U.S.`/`Ph.D.` e decimais).
  * **4.026** registros tiveram espaços normalizados e **131** receberam correção Unicode/encoding via `ftfy` + `NFKC`.
  * Zero registros descartados por nulidade, duplicidade ou ambiguidade de gabarito.
* **Rotulagem em 3 camadas (`src/answer_labeling.py`):**
  1. **Determinística (`1.225/1.800`):** match exato normalizado (`1.007`), abstenções explícitas (`185`), erro numérico direto (`27`), lista equivalente (`5`) e binário oposto (`1`).
  2. **Duplo-juiz cego *cross-family* (`392` pares únicos):** *Google Gemini 3.1 Flash Lite* e *OpenAI GPT-OSS 120B* atingiram **89,03% de concordância** e **Kappa de Cohen $\kappa = 0,7223$** (`507` linhas por consenso).
  3. **Adjudicação manual (`43` divergências únicas / `68` linhas):** 100% inspecionadas e justificadas manualmente, além da exportação de [auditoria_rotulagem_amostra.csv](data/processed/auditoria_rotulagem_amostra.csv) (`90` casos).
  * **Distribuição final (`1.800` pares):** `1.250` acertos, `365` erros factuais e `185` abstenções seguras.

### Principais Resultados e Visualizações

![Desempenho Base dos Modelos: Impacto do RAG](reports/figures/fig1_desempenho_base_modelos.png)

| Modo | Modelo | Acurácia Base | Verbalizada (ECE / AUROC) | Autoconsistência N=3 (ECE / AUROC) | Score Combinado OOF (ECE / Brier / AUROC) |
|---|---|:---:|:---:|:---:|:---:|
| **Sem Contexto** | Gemini 3.1 Flash Lite | 58,3% | `0,310` / `0,774` | `0,255` / `0,787` | **`0,044`** / `0,161` / **`0,821`** |
| **Sem Contexto** | GPT-OSS 120B | 42,0% | `0,134` / `0,897` | `0,098` / `0,886` | **`0,041`** / **`0,117`** / **`0,913`** |
| **Sem Contexto** | Qwen 3.8 27B | 35,7% | `0,398` / `0,824` | `0,221` / `0,850` | **`0,036`** / `0,140` / **`0,868`** |
| **Com Contexto (RAG)** | Gemini 3.1 Flash Lite | 93,0% | `0,066` / `0,588` | `0,039` / `0,776` | **`0,015`** / `0,043` / `0,759` |
| **Com Contexto (RAG)** | GPT-OSS 120B | 92,7% | `0,041` / `0,723` | `0,059` / `0,699` | **`0,026`** / `0,064` / `0,687` |
| **Com Contexto (RAG)** | Qwen 3.8 27B | **95,0%** | `0,032` / `0,685` | `0,046` / `0,730` | **`0,014`** / **`0,037`** / **`0,771`** |

![Curvas de Calibração Sem Contexto](reports/figures/fig2_curvas_calibracao.png)

![Onde a Confiança Verbalizada Mais Falha por Categoria](reports/figures/fig6_falhas_por_segmento.png)

![Otimização Financeira de Custo Total por Limiar](reports/figures/fig5_custo_vs_limiar.png)

### 5. Comparativo de Soluções Alternativas (Prós e Contras)

Para a operação base (**Médio Risco 20:1**, `100.000 chamados/mês`, `Qwen 3.8 27B + RAG`), avaliamos três arquiteturas de implantação:

| Arquitetura | Automação | API / mês | Custo Total / mês | Prós | Contras |
|---|:---:|:---:|:---:|---|---|
| **A. Limiar Único (1 chamada rápida, $\tau=0,91$)** | 89,7% | R\$ 31 | R\$ 302,0 mil | Menor latência e custo mínimo de tokens. | Perde poder de separação em perfis de alto risco (50:1). |
| **B. Score Combinado 1+3 (100% do tráfego, $\tau^*=0,94$)** | 84,7% | R\$ 110 | R\$ 292,5 mil | Máxima robustez estatística (funciona até em 50:1 com -11,3%). | Multiplica por ~4 o gasto de tokens e a latência de resposta. |
| **C. Roteamento em Cascata (2 estágios - Recomendada)** | **92,0%** | **R\$ 39** | **R\$ 288,0 mil** | **Menor custo global; aciona autoconsistência em apenas 10,0% do tráfego (-64% API).** | Exige orquestração de dois limiares ($\tau_{\text{low}}=0,70$, $\tau_{\text{high}}=0,92$, $\tau_{\text{comb}}=0,93$). |

#### Matriz de Recomendação por Perfil de Risco (`Qwen 3.8 27B • Score Combinado`)

| Cenário Operacional | Razão $C_{\text{erro}} : C_{\text{rev}}$ | $\tau^*$ | Automação | Erro ao Cliente | Custo Mensal | Economia vs. Humano |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Helpdesk Interno** (RAG) | 5:1 (R\$ 30 : R\$ 6) | `0,64` | 96,3% | 3,11% | R\$ 112,1 mil | **-81,3%** |
| **Suporte Cliente SaaS** (RAG) | 20:1 (R\$ 120 : R\$ 6) | `0,94` | 84,7% | 1,97% | R\$ 292,5 mil | **-51,3%** |
| **Financeiro / Regulado** (RAG) | 50:1 (R\$ 300 : R\$ 6) | `0,98` | 61,3% | 1,63% | R\$ 532,1 mil | **-11,3%** |
| **Sem Contexto RAG** ($\ge 20:1$) | $\ge 20:1$ | $\ge 0,84$ | 0,7% | 0,00% | R\$ 596,0 mil | Escalar N1 |

### 6. Conclusão, Plano de Ação, Limitações e Próximos Entregáveis

#### Plano de Ação (O Quê, Quem e Quando)
| Prazo | Ação Específica | Responsável | Métrica de Sucesso |
|---|---|---|---|
| **Semanas 1–2** | Implantar `Qwen 3.8 27B + RAG + Estágio 1` em *shadow mode* (sem envio automático), coletando 1.000 tickets reais em PT-BR. | Engenharia de IA & Dados | Base interna rotulada para recalibrar coeficientes da Regressão Logística. |
| **Semanas 3–4** | Ativar **Roteamento em Cascata** com limiar conservador e fila assistida de revisão humana N1 para zona cinzenta e abstenções. | Product Manager de IA & Operações CX | Erro ao cliente $\le 2,0\%$ e queda inicial $\ge 40\%$ na fila manual N1. |
| **Mês 2+** | Monitorar semanalmente o *drift* de calibração (ECE por categoria), expandir a base documental RAG e avaliar APIs pagas com `logprobs`. | BI / Analytics & Curadoria de Conhecimento | ECE sustentado $< 0,05$ e automação segura $\ge 80\%$. |

#### Limitações Metodológicas
* **Domínio e idioma:** `HaluEval` traz perguntas enciclopédicas em inglês; métricas reais podem variar em suporte corporativo em português.
* **RAG ideal (*oracle context*):** No modo `com_contexto`, o trecho correto é sempre fornecido; falhas de busca vetorial em produção adicionam ruído.
* **Ausência de `logprobs`:** Os 3 endpoints gratuitos testados não habilitaram `logprobs` (`HTTP 400`).
* **Premissas simuladas de custo:** Os valores unitários de erro/revisão (e revisão humana 100% eficaz) são hipóteses ajustáveis no simulador interativo de [reports/relatorio-completo.html](reports/relatorio-completo.html).

#### Entregáveis Adicionais Sugeridos para Exploração Futura
1. **Piloto em PT-BR:** Coletar e rotular 500 chamados reais anonimizados da empresa para calibração no domínio local.
2. **Teste de RAG ruidoso:** Avaliar robustez de *groundedness* inserindo trechos distratores e contexto ausente.
3. **Benchmark com `logprobs` pagos:** Quantificar o ganho marginal de `logprobs` no Estágio 1 da cascata.
4. **Monitoramento de *Calibration Drift*:** Painel semanal contínuo de ECE, taxa de abstenção e concordância dos revisores humanos.

---

## Estrutura do Repositório

```text
Estudo de Caso Google/
├── docs/                                   # PDFs oficiais do curso, briefing e plano de implementação
├── HaluEval/                               # Dados brutos originais (ignorados pelo Git, somente leitura)
├── data/
│   ├── interim/                            # Inventário, amostra estratificada, piloto, relatórios e cache
│   └── processed/                          # dataset_analise, auditoria e tabelas finais (.csv / .parquet)
├── src/
│   ├── __init__.py
│   ├── data_prep.py                        # Auditoria, limpeza textual e amostragem estratificada
│   ├── llm_runner.py                       # Cliente multimodelo (Google AI Studio + Groq) com cache JSONL
│   ├── confidence_scorers.py               # Confiança verbalizada, autoconsistência (N=3) e groundedness
│   ├── answer_labeling.py                  # Rotulagem em 3 camadas, duplo-juiz e adjudicação manual
│   └── metrics_and_costs.py                # ECE, Brier, AUROC, Score Combinado OOF, custos e figuras
├── notebooks/
│   └── estudo_caso_confianca_genai.ipynb   # Notebook completo executado nas 6 fases do curso
├── reports/
│   ├── figures/                            # 6 gráficos analíticos em alta resolução (.png e .svg)
│   ├── assets/                             # analytics_payload.json/.js, report.css e report_app.js
│   ├── relatorio-completo.html             # Relatório web interativo + simulador de custos/limiar
├── .gitignore                              # Protege .env, .venv/, dados brutos e caches locais
├── pyproject.toml                          # Dependências Python gerenciadas via uv
├── uv.lock                                 # Lockfile reprodutível
└── README.md                               # Este documento
```

## Como Reproduzir

```powershell
# 1. Instalar dependências no ambiente virtual gerenciado pelo uv
uv sync

# 2. (Opcional) Recoletar respostas via API - crie um arquivo .env local com:
#    GEMINI_API_KEY=...
#    GROQ_API_KEY=...
uv run python -m src.data_prep --sample-size 300 --pilot-size 10 --seed 42
uv run python -m src.llm_runner --full
uv run python -m src.confidence_scorers

# 3. Reexecutar métricas, figuras e payload analítico a partir dos dados/caches
uv run python -m src.metrics_and_costs

# 4. Reexecutar o notebook completo
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/estudo_caso_confianca_genai.ipynb

# 5. Abrir o relatório web interativo ou o PDF de apresentação diretamente (sem backend)
Start-Process "reports/relatorio-completo.html"
Start-Process "reports/linkedin-carrossel.pdf"
```

---

*Projeto desenvolvido em Português (PT-BR) como Estudo de Caso de Portfólio - Google Data Analytics Capstone.*
