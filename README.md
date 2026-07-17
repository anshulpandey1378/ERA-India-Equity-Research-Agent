# ERA India — Equity Report Agent

An agentic equity-research and valuation workflow built specifically for NSE and BSE listed companies.

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Research_API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Deployable-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live_Demo-Open_ERA-16A085)](https://era-india-equity-report-agent.onrender.com)

ERA India turns a company ticker and peer set into a structured research package: historical financial analysis, forward estimates, relative valuation, driver-based DCF, investment narrative, risk assessment, and matching HTML/PDF output.

This is a finance-and-AI portfolio project. It demonstrates how equity-research judgement can be translated into a repeatable agent workflow; it is not investment advice or a production recommendation engine.

**[Try the live ERA India demo](https://era-india-equity-report-agent.onrender.com)**

## Product walkthrough

### Research workspace

Build and revisit structured company coverage from one research desk.

![ERA India research workspace](docs/assets/era-research-workspace.png)

### Institutional-style report output

ERA turns the completed workflow into matching HTML and PDF research deliverables.

![ERA equity report cover](docs/assets/era-report-cover.png)

### Forecasting and operating model

Historical financials feed a transparent forward model with visible revenue, EBITDA and margin assumptions.

![ERA earnings and outlook](docs/assets/era-earnings-outlook.png)

### Evidence-aware valuation

The engine discloses method eligibility, exclusions, assumptions, confidence and valuation range instead of hiding weak evidence behind a single target price.

![ERA valuation evidence](docs/assets/era-valuation-evidence.png)

## Why this project exists

Most open-source report agents are designed around US tickers and generic valuation assumptions. ERA India adapts the workflow for Indian listed equities and makes the core finance decisions visible instead of treating valuation as a black box.

Key additions include:

- NSE/BSE ticker normalization and Indian-market data fallbacks.
- Revenue forecasts that begin with company history and converge toward a configurable nominal-GDP anchor.
- CAPM-based cost of equity using NIFTY 50 beta and a historical NIFTY excess-return diagnostic.
- Company debt cost and current market-value capital weights for WACC.
- Peer EV/EBITDA and forward P/E cleaning, target exclusion, dispersion checks, and evidence diagnostics.
- Valuation applicability gates for banks, NBFCs, insurers, and diversified conglomerates.
- Evidence-weighted method selection that gives unsuitable or under-supported methods zero weight.
- One canonical report pipeline shared by the terminal and web application.
- A portfolio-demo mode with a bundled sample report and guarded live trials.

## Research workflow

```mermaid
flowchart LR
    A["NSE/BSE ticker + peer set"] --> B["Financial and market data"]
    B --> C["Historical normalization"]
    C --> D["Revenue and margin forecast"]
    D --> E["DCF / EV-EBITDA / Forward P-E"]
    E --> F["Research agents"]
    F --> G["ERA HTML report"]
    G --> H["Matching PDF"]
```

## Valuation framework

ERA chooses methods according to business economics instead of forcing every company through the same template.

| Company profile | Primary treatment |
|---|---|
| Operating company with comparable peers | Driver-based FCFF DCF plus eligible forward EV/EBITDA and P/E evidence |
| Diversified conglomerate | Driver-based FCFF DCF; consolidated EV/EBITDA is excluded when mixed business economics make it unsuitable |
| Bank, NBFC, or insurer | Industrial EV/EBITDA and standard FCFF are blocked; P/B and residual-income methods are the intended extension |
| Weak, incompatible, or insufficient peer set | The affected relative-valuation method is disclosed as excluded and receives zero synthesis weight |

Valuation weights remain configurable. Wide method dispersion is surfaced as a diagnostic rather than hidden by a single point estimate.

## Application experience

The web application provides:

- Indian ticker and company setup.
- Optional peer selection.
- Live pipeline progress and logs.
- Research archive with HTML and PDF access.
- A pre-generated Reliance Industries sample.
- One guarded live generation per portfolio visitor.

## Repository structure

```text
era_equity/
├── core/
│   ├── config/                 # Safe configuration template
│   └── src/                    # Forecasting, valuation and report pipeline
├── demo_samples/               # Bundled portfolio sample
└── web_app/                    # FastAPI application and ERA interface

Dockerfile                      # Container runtime
render.yaml                     # Free Render deployment blueprint
requirements.txt                # Python dependencies
```

## Run locally

Create the local configuration file:

```bash
cp era_equity/core/config/config.ini.example era_equity/core/config/config.ini
```

Add provider credentials to `config.ini`, then install and launch:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn era_equity.web_app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`.

## Container deployment

The repository includes a Docker runtime and a Render Blueprint. Provider credentials must be stored in the hosting platform's protected environment-variable panel—never in Git.

Required deployment variables:

- `FMP_API_KEY`
- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `OPENAI_MODEL_NAME`

Portfolio controls are configured through `ERA_DEMO_MODE`, `ERA_DEMO_DAILY_LIMIT`, and `ERA_DEMO_MAX_CONCURRENT`.

## Current scope and roadmap

Completed showcase scope:

- Indian market data and ticker handling.
- Dynamic forecast, WACC, DCF, EV/EBITDA, forward P/E, and method-evidence foundations.
- Agent-written research sections.
- Unified professional HTML/PDF output.
- Deployable research dashboard.

Planned research extensions:

- Bank-specific P/B and residual-income valuation.
- Earnings-call intelligence and management-guidance tracking.
- Shareholding, promoter-pledge and governance monitoring.
- Segment-level revenue and margin modelling.
- Segment-aware SOTP for diversified businesses with sufficiently detailed segment evidence.
- Broader cross-sector valuation regression testing.

## Open-source foundation

ERA India is an independent derivative portfolio project built on selected components of [AI4Finance Foundation's FinRobot](https://github.com/AI4Finance-Foundation/FinRobot). The application architecture, Indian-market adaptations, valuation extensions, report unification, deployment controls, and ERA interface are modifications made for this project.

The original copyright and Apache 2.0 attribution are retained in [NOTICE](NOTICE) and [LICENSE](LICENSE). ERA India is not affiliated with or endorsed by AI4Finance Foundation.

## Disclaimer

Generated reports may contain incomplete, delayed, estimated, or AI-generated information. Outputs must be independently verified and must not be treated as investment advice, a solicitation, or a recommendation to transact in securities.
