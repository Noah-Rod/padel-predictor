# MS4 Summary — Padel Predictor

> Working draft for `docs/ms4_summary.pdf` (max. 2 pages, due 10.01.2027).
> **Not deployed yet (04.12):** the repository variable `GCP_PROJECT_ID` is not
> set, so the Deploy workflow only publishes the image and skips the Cloud Run
> job. Run `deploy/gcp-setup.sh` once (README, "Deploy to Cloud Run") before the
> first bullet below is true.
> Section 2 waits for the MS3 reviews (10.12). Fill in the live URL, the video
> link and the numbers of the last runs, then delete this quote block and export
> with `python docs/build_pdf.py docs/ms4_summary.md`.

**Noah Rodriguez** · [github.com/Noah-Rod/padel-predictor](https://github.com/Noah-Rod/padel-predictor) · live app: _URL_ · video: _link_

## 1 What changed since MS3

**What works now that did not before.**

- **The system is deployed.** Every push to `main` builds one image with the commit baked in and deploys it to Cloud Run as two services: the Streamlit front end (the live app) and the FastAPI service. Cloud Run pulls from Artifact Registry, not GHCR, so the image goes to both. The workflow logs in to Google Cloud without a key (Workload Identity Federation); the two API keys live in Secret Manager. `deploy/gcp-setup.sh` creates all of it once. *Where:* `.github/workflows/deploy.yml`, `deploy/gcp-setup.sh`.
- **The deployed version is known.** `/health` returns the commit, the champion's version and the last match it was trained on; the page shows the same under its header. The deploy fails if the freshly deployed API reports another commit than the one just built.
- **Monitoring.** `padel monitor` runs after every inference run: the population stability index of each input, of the last 28 days plus the scheduled matches, against the champion's last year of training matches; the same for the favourite's predicted chance; the live log loss of the stored predictions next to the provider's Elo, and of the champion's own predictions against its test log loss; the dates of the newest match and ranking. A significant drift is a warning on the run, every report is a W&B `monitoring` run, and the front end has a Monitoring view. *Where:* `inference/monitoring.py`, `.github/workflows/inference-pipeline.yml`, `ui/app.py`.
- **The ranking lag is measured, not assumed** (open at MS3 under MS2 point A1). A ranking snapshot counted as published seven days after its label date. The store records when a live run first saw each one: the rankings dated 09.11 to 30.11 were all there on their own Monday, 0.5 to 0.6 days after their date, so `features.rankings_publication_lag_days` is now 1 (`e9377c0`). I measured the switch before making it: `padel ranking-lag` rebuilds the features with each lag on the same split (`a895e50`), and on the live store the model on one day differed from the model on seven by +0.0015 log loss, [−0.0042, +0.0073], on 687 test matches. Champion v19, fitted on the seven-day rule, scored within 0.0003 of a model retrained on the new one, so it stayed. The data report no longer counts the first ranking a live run ever saw, which only dates the start of the observation (`958a5a1`). *Where:* `config/settings.yaml`, `training/experiments.py` (`run_ranking_lag`), `features/report.py`.
- **Fixes found by reviewing the pipelines.** *Leakage:* an untimed later round of a day was replayed before that morning's timed earlier round, so its result reached the earlier match's features; a day is now ordered by round first (`bb9ebf7`, `db3bfc8`). Tournaments of the same week could sit on both sides of the train/test split (`b61bbb5`). *Registry:* any W&B error read as an empty registry, which would have made the provider's Elo champion again; only W&B's own "not found" does now (`71e5e2d`, `b174afb`). *Serving:* a matchup entered the other way round gave a different probability (`f45416f`); a Hopsworks outage at startup would have crash-looped the API (`26a29fb`); the track record could score a prediction against the other pair after a name correction (`2d9877a`). *Ingestion:* finals west of UTC could fall between backfill chunks, and qualifying draws were not left out (`8fdf6b6`); a `gs://` store read nothing (`2602bbd`).

**Key decisions, and why.** *Drift is a signal for me, not a retraining trigger*: training already runs after every feature run, so what drift adds is the case where the inputs changed, which a retrained model would quietly learn. *The reference is the champion's last year, not all its training rows*: the in-house Elo spreads out and partnership counts grow with history, so against the first seasons both look drifted forever. *Drift counts only above the sampling noise*: a month's hundred matches have a PSI of about 0.1 with no drift, so each input is also compared with same-size random samples of the reference. *Cloud Run over a Hugging Face Space*: the architecture planned it since MS1, the course credits pay for it, and the services scale to zero between visitors.

**Look at first.** (1) The live app and its Monitoring view. (2) The latest *Deploy* run: its summary lists the URLs and the commit `/health` reported. (3) The latest *Inference pipeline* run: its summary ends with the monitoring report.

**Results** _(fill in from the last runs before the deadline)_.

**What it cost.** _(to fill in)_

## 2 Response to MS3 reviews

_Not yet: the reviews arrive on 10.12.2026._
