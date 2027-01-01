# TailRisk Lab

Quantitative research platform for **Adaptive Extreme Value Learning for Tail Risk Estimation in Indian Equity Markets**.

## Platform Architecture

- **Web & Live API Server (`server.ts`)**: Express + Vite full-stack server running on port 3000 executing real statistical computations in TypeScript (`server/mathUtils.ts`, `server/evtEngine.ts`, `server/modelsEngine.ts`, `server/backtestEngine.ts`, `server/dataPipeline.ts`).
- **Frontend (`src/`)**: React 19, TypeScript, Tailwind CSS v4 (dark/light dual theme), TanStack Query, and Recharts across 14 research pages.
- **Data Storage (`data/`)**:
  - `data/raw/yahoo/` & `data/raw/india_vix/` — unmodified raw JSON payloads with SHA-256 checksums.
  - `data/processed/` — separated prices, log returns, daily losses (`L_t = -log(P_t/P_{t-1})`), and rolling volatility.
  - `data/metadata/` — generated `coverage_report.json`, `data_sources.json`, `missing_values.json`, and `asset_universe.json`.
- **Experiment Registry (`experiments/`)**: Persisted JSON configurations and outputs for walk-forward runs, ablations A–H, and synthetic stress tests.
- **Companion Python Modules (`backend/`)**: Standalone FastAPI + SciPy reference implementation for local Python workflows.

## Commands

```bash
# Install dependencies
npm install

# Download / refresh historical Indian market datasets (2010–present)
npx tsx scripts/download_data.ts

# Run mathematical & statistical validation test suite
npx tsx server/tests/run_tests.ts

# Start TailRisk Lab in development (port 3000)
npm run dev

# Build for production
npm run build
```

## Key Methodological Safeguards

- Positive loss sign convention (`L_t = -r_t`).
- Strictly chronological walk-forward estimation with zero look-ahead bias.
- Exact exponential limit for GPD when `|ξ| < 1e-6` and explicit refusal to report finite Expected Shortfall when `ξ ≥ 1`.
- Clear separation between synthetic stress scenarios and historical Indian equity market results.
- Explicit distinction between exponential adaptive forgetting (`w_i = λ^(t-i)`) and certified machine unlearning.
- Yahoo Finance public chart API disclosure (not an official NSE/BSE exchange API) and survivorship bias acknowledgement.
