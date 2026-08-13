# FinTech Project - Part B

Part B: funds, sentiment, and the app (DFF Stations 3-4). This folder is also your
public GitHub repository; the app entrypoint is streamlit_app.py at the root.

## How to run

From the `fins-agent` repository root on macOS/Linux:

    ./.venv/bin/python -m pip install -r fins2026/z5532170_projectB/requirements.txt
    ./.venv/bin/python -m streamlit run fins2026/z5532170_projectB/streamlit_app.py

Open `http://localhost:8501` and keep the terminal open. To reproduce the
analysis before running the app, change into this Part B folder and run
`../../.venv/bin/python scripts/run_part_b.py`. This rebuild uses 2021-2022 for
sentiment-model discovery and leaves 2023 untouched for the holdout test. NLTK from
`requirements-dev.txt` is required only for that build step.

## Investor views

- **Overview:** introduces the research question, datasets, walk-forward design,
  sentiment holdout, principal findings, limitations, and navigation through the
  evidence.
- **Compare funds:** filter the product menu, compare typed performance metrics,
  inspect common-period growth, compare sample and shrinkage covariance, and
  download the visible table.
- **Fact sheet:** select a fund, review risk and return, inspect drawdown, largest
  and smallest holdings, and sector allocation through time.
- **Build allocation:** combine up to five funds, normalise allocation points,
  and inspect common-period portfolio performance.
- **News sentiment:** read an expanding-window Fear & Greed gauge; compare plain
  and finance-extended VADER; inspect smoothed sector indices, confidence and
  thin-coverage warnings; switch between gross/net discovery and holdout results;
  and test transaction-cost sensitivity.

## Backtest conventions

- Equity and combined funds use 252-session estimation windows and annualisation.
- Crypto-only funds retain their native seven-day calendar, with a 365-observation
  estimation window and 365-day annualisation.
- Headlines are scored individually, averaged by ticker-day, and assigned to the
  next equity trading session using the complete market calendar.
- The coverage-aware sentiment fund shrinks sparse ticker scores toward sector
  scores using article-count confidence. Its displayed return deducts 25 basis
  points per unit of one-way turnover; the app and report show four cost scenarios.
- All signal evidence and model/cost return paths are precomputed under `results/`;
  the deployed app only filters these artifacts and remains lightweight.
- The baseline menu includes equal weight, minimum variance, maximum Sharpe and
  risk parity for equity, crypto and combined families. A Ledoit-Wolf
  minimum-variance track is retained as a separately labelled robustness test.
- The custom finance lexicon is transparent in `results/tables/finance_lexicon.csv`.
  Each sentiment model selects its settings on 2021-2022 only and is then compared
  on the untouched 2023 holdout after 25-basis-point turnover costs.

Load raw data through src/data_access.py (see context/DATA_GUIDE.md); never commit
raw data. The deployed app, by contrast, reads your precomputed artifacts from
results/ - those ARE committed.

## What is here

- streamlit_app.py    the app entrypoint (repo root)
- .streamlit/         app config
- PROJECT_BRIEF.md    the full assignment brief for your course (read this first)
- src/                your code (data_access is provided; portfolios/sentiment/fusion are yours)
- scripts/            runnable scripts that reproduce your results
- results/            your outputs: figures in results/figures/, tables in results/tables/, app data artifacts in results/data/
- context/            provided data guide and project context (do not edit)
- report/             your report - see report/OUTLINE.md (author in Word, submit report.pdf)
- ai/                 your prompt logs and AI notes
- requirements-dev.txt build/repro-only deps (nltk); keep them out of the deployed app
- AGENTS.md / CLAUDE.md   replace the stub for your tool (you need just one) with your own

## Deploy + hand in

This folder is its own GitHub repo, independent of fins-agent. Your AI agent can run
the check and push the repo; the browser deploy is yours (it needs your login). See
PROJECT_BRIEF.md Appendix D and docs/STUDENT_DEPLOY.md (in this folder). In short:

    python scripts/check_handin.py        # your agent can run this
    # commit your precomputed app artifacts under results/ (the app reads them)
    # git init in this folder, then push the contents to a NEW private GitHub repo

Then YOU connect the repo on share.streamlit.io (entrypoint streamlit_app.py). At
hand-in, make the repo PUBLIC, submit the live URL + repo link, and also zip this
whole folder and upload the zip to Moodle.
