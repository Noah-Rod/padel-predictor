# MS4 Summary — Padel Predictor

> Working draft for `docs/ms4_summary.pdf` (max. 2 pages, due 10.01.2027).
> Section 2 waits for the MS3 reviews (10.12). Fill in the live URL, the video
> link and the numbers of the last runs, then delete this quote block and export
> with `python docs/build_pdf.py docs/ms4_summary.md`.

**Noah Rodriguez** · [github.com/Noah-Rod/padel-predictor](https://github.com/Noah-Rod/padel-predictor) · live app: _URL_ · video: _link_

## 1 What changed since MS3

**What works now that did not before.**

- **The system is deployed.** Every push to `main` builds one image with the commit baked in and deploys it to Cloud Run as two services: the Streamlit front end (the live app) and the FastAPI service. Cloud Run pulls from Artifact Registry, not GHCR, so the image goes to both. The workflow logs in to Google Cloud without a key (Workload Identity Federation); the two API keys live in Secret Manager. `deploy/gcp-setup.sh` creates all of it once. *Where:* `.github/workflows/deploy.yml`, `deploy/gcp-setup.sh`.
- **The deployed version is known.** `/health` returns the commit, the champion's version and the last match it was trained on; the page shows the same under its header. The deploy fails if the freshly deployed API reports another commit than the one just built.
- **Monitoring.** `padel monitor` runs after every inference run: the population stability index of each input, of the last 28 days plus the scheduled matches, against the champion's last year of training matches; the same for the favourite's predicted chance; the live log loss of the stored predictions against the champion's test log loss; the dates of the newest match and ranking. A significant drift is a warning on the run, every report is a W&B `monitoring` run, and the front end has a Monitoring view. *Where:* `inference/monitoring.py`, `.github/workflows/inference-pipeline.yml`, `ui/app.py`.

**Key decisions, and why.** *Drift is a signal for me, not a retraining trigger*: training already runs after every feature run, so what drift adds is the case where the inputs changed, which a retrained model would quietly learn. *The reference is the champion's last year, not all its training rows*: the in-house Elo spreads out and partnership counts grow with history, so against the first seasons both look drifted forever. *Cloud Run over a Hugging Face Space*: the architecture planned it since MS1, the course credits pay for it, and the services scale to zero between visitors.

**Look at first.** (1) The live app and its Monitoring view. (2) The latest *Deploy* run: its summary lists the URLs and the commit `/health` reported. (3) The latest *Inference pipeline* run: its summary ends with the monitoring report.

**Results** _(fill in from the last runs before the deadline)_.

**What it cost.** _(to fill in)_

## 2 Response to MS3 reviews

_Not yet: the reviews arrive on 10.12.2026._
