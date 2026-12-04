# 🎾 Padel Predictor

**Predicts the winner of a professional padel match before it is played** — the
probability that team A beats team B, for every fixture up to seven days ahead,
refreshed daily.

[![Feature pipeline](https://github.com/Noah-Rod/padel-predictor/actions/workflows/feature-pipeline.yml/badge.svg)](https://github.com/Noah-Rod/padel-predictor/actions/workflows/feature-pipeline.yml)
[![Training pipeline](https://github.com/Noah-Rod/padel-predictor/actions/workflows/training-pipeline.yml/badge.svg)](https://github.com/Noah-Rod/padel-predictor/actions/workflows/training-pipeline.yml)
[![Inference pipeline](https://github.com/Noah-Rod/padel-predictor/actions/workflows/inference-pipeline.yml/badge.svg)](https://github.com/Noah-Rod/padel-predictor/actions/workflows/inference-pipeline.yml)
[![CI](https://github.com/Noah-Rod/padel-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/Noah-Rod/padel-predictor/actions/workflows/ci.yml)

Built for HSLU **MLOps HS26 (I.BA_MLOPS)** as three automated pipelines: a
feature pipeline that ingests live results, a training pipeline that retrains
and promotes models, and an inference pipeline that serves predictions.

| | |
| --- | --- |
| 🌐 **Live app** | _Cloud Run URL goes here after the first deploy ([Deploy to Cloud Run](#deploy-to-cloud-run))_ |
| 🎬 **Video pitch** | _Recorded at MS4 — link goes here_ |
| 📄 **Docs** | [`docs/`](docs/) — proposal and milestone summaries |

---

## Architecture

![FTI architecture](docs/architecture.svg)

### How it runs

Which tool does what, what starts each workflow, and what flows where:

![Tools, triggers and data flow](docs/system.svg)

| Layer | Production | Offline (tests, fresh clone) |
| --- | --- | --- |
| Feature store | **Hopsworks** offline DELTA feature groups (`raw_matches_v2`, `raw_rankings_v2`, `match_features_v2`, `predictions_v2`), `PADEL_FEATURE_STORE_URI=hopsworks://<project>` | versioned Parquet snapshots under `data/feature_store` |
| Tracking & registry | **Weights & Biases** runs (tagged `plan-free` / `plan-paid`) and `model` artifacts with a `champion` alias, `PADEL_TRACKING=wandb` | the same contract on disk under `data/model_registry` |
| Orchestration | GitHub Actions cron + `workflow_dispatch` | the `padel` CLI |
| Serving | **Cloud Run**: the Streamlit front end and the FastAPI service, one image per commit from Artifact Registry | `docker compose up` or `padel ui` / `padel serve` |
| Monitoring | `padel monitor` after every inference run: drift per input, live track record, logged to W&B (job type `monitoring`) and shown on the front end | the same report from the local store |

The offline backends exist so that a reviewer can clone and run everything
without an account; the scheduled workflows use the hosted ones, because a
GitHub Actions runner starts with an empty disk every time. Every feature run
ends with `padel data-report` in its step summary: counts per season and tier,
the baselines on the test split, and when each weekly ranking was first seen,
all read back from the store.

| Pipeline | Trigger | What it does |
| --- | --- | --- |
| **1. Feature** | daily cron 04:15 UTC, plus backfill on demand | Fetches results, fixtures and ranking snapshots, rebuilds features, upserts them into the Hopsworks feature store |
| **2. Training** | weekly cron, plus on demand | Reads the feature store, trains, evaluates against the provider's Elo, logs the run to Weights & Biases and moves the `champion` alias if better |
| **3. Inference** | daily cron 06:00 UTC, plus on demand from the UI | Loads the champion model, predicts upcoming fixtures, stores the predictions, then reports the drift of the champion's inputs and its live track record ([Monitoring](#monitoring)) |
| Deploy | every push to `main` | Builds the image with the commit baked in, publishes it to GHCR and Artifact Registry, deploys the front end and the API to Cloud Run and checks that `/health` reports that commit |
| Experiments | on demand (`experiments.yml`) | On the training split: **ablation** retrains without each of partnership, form and rest; **training window** fits only on the last 30, 24, 18, 12 and 6 months (features still built from all history); **Elo K** rebuilds the features with other K-factors for the in-house Elo and picks one on validation folds inside the training period. Each variant is logged to W&B under its experiment's job type, with its interval against the provider's Elo and against the reference model. Registers nothing |

### What the model sees

Six team-difference features (team A minus team B), all replayed in
chronological order so a row only ever sees matches that finished earlier.
Padel is played in pairs, so each player-level value is first aggregated to the
pair:

| Feature | Team value |
| --- | --- |
| `elo_diff` | mean of the two players' in-house Elo (start 1500, K = 48) |
| `rank_points_diff` | sum of the two players' official points, from the last ranking snapshot **published before** the match |
| `form_diff` | mean of the two players' win rates over each player's last 5 matches, with any partner (0.5 without history) |
| `rest_days_diff` | days since the pair's most recently active player last played, capped at 60 (14 if never seen) |
| `partnership_diff` | matches this exact pair has played together before |
| `tier_level` | ordinal tier of the event: major and finals 4, p1 3, p2 2, FIP Platinum and Gold 1 |

A new partnership starts at `partnership = 0`, but Elo, form and rest stay per
player, so two strong players who just paired up keep their strength.
Teams are assigned to side A or B by a hash of the two pair names, never by
the source's (seeded) order, so the label is balanced.

A player without ranking points counts as 0 points, on purpose. The feature is
one difference per match, so a missing value could not say which pair is the
unknown one; a 0 keeps the direction, and a pair outside the ranking lists is
nearly always the weaker one. Leaving the value missing was tried on the live
store (training run of 22.11.2026): the test log loss went from 0.492 to 0.518,
and from 0.495 to 0.501 on the matches the provider rates, so it was reverted.

The provider's own Elo is **not** a feature: it is the baseline. Its win
probability (`provider_elo_prob`, mean of the two players' provider Elo) is
stored next to each feature row and scored on exactly the same test matches as
the model.

A few design decisions carry most of the weight:

- **One feature definition.** Training and inference both import
  `build_feature_frame` from [`src/padel_predictor/common/features.py`](src/padel_predictor/common/features.py).
  There is no second implementation anywhere, so training and serving cannot drift apart.
- **No leakage by construction.** A match's own result is folded into the rolling
  state only *after* its feature row is built. A unit test asserts it: flipping a
  match's winner must not change that match's features.
- **Rankings join on publication time.** Ranking snapshots are weekly and a
  tournament runs Wednesday to Sunday, so a snapshot labelled with a tournament
  week can already contain that week's results. Each player gets the latest
  snapshot published strictly before the scheduled start. Unit tests cover the
  published-after-the-week and published-exactly-at-the-start cases.
- **One publication rule for history and for today.** The provider gives no
  publication time, so every snapshot counts as published
  `features.rankings_publication_lag_days` (1) after the date it is labelled
  with (`publication_times` in `common/features.py`). When it was fetched plays
  no part: a backfill fetches a snapshot months later and the daily run within
  days, and joining on the fetch time served the model rankings up to a week
  fresher than any it was trained on. The store still records when a live run
  first saw each snapshot, and `padel data-report` lists those delays at the end
  of every feature run. The lag is that measured delay: the rankings dated 09.11
  to 30.11.2026 were all there at the daily run on their own Monday, 0.5 to 0.6
  days after their date, so a ranking counts from the next day. It was an
  assumed seven days until 04.12.2026; `padel ranking-lag` on the live store
  showed no measurable difference for the model (+0.0015 log loss,
  [−0.0042, +0.0073]). A change of the lag applies to backfilled and live
  snapshots alike at the next rebuild, with no rewrite of the store.
  A snapshot first seen more than a week after its date keeps that time.
- **Same-day rounds replay in draw order.** Matches without an announced start
  time fall back to midnight of the day played, and the provider times some
  matches of a day and not others. Within a day the round therefore decides
  before the clock, so an untimed quarter-final is never replayed before that
  morning's timed round of 16 and cannot leak into it.
- **The champion is judged on matches it has never seen.** The test set is the
  newest fifth of the store, so backfilling older history moves it back in time,
  and the current champion may have been trained on matches that are now test
  matches. Every model records the last match it was trained on (`train_end`),
  and the candidate and the champion are both scored only on test matches after
  it, leaving out any tournament the champion saw part of. With fewer than 100
  such matches nothing is promoted. A unit test registers a champion that has
  memorised half the test window and checks it does not block a better candidate.
- **The provider's Elo is the first champion.** An empty registry does not
  promote the first trained model by default: the training pipeline first
  registers the provider's Elo as a model (`training/baseline.py`, reading
  `provider_elo_prob`, 0.5 where the provider has no rating) and makes it the
  champion. A trained model is served only once it beats it by
  `min_improvement` on the test matches the provider has a rating for: on the
  others the provider is a 0.5 fill, and beating a coin flip there is not
  beating the provider. Only when the provider rates fewer than
  `min_comparison_rows` test matches (no ranking history, as on the free plan)
  is the whole test set used, and the promotion reason says so. A candidate
  that beats a trained champion has to pass the same bar before it replaces it:
  a registry that already held trained models never started from the provider's
  Elo, and beating such a champion says nothing about beating the provider.
  `training.promotion.provider_elo_first_champion: false` turns this off.
- **The success criterion is measured where the provider has a rating.** The
  model beats the provider's Elo only if the whole 95 % bootstrap interval of
  the log-loss difference lies below zero on the rated test matches
  (`covered_*` metrics, tag `success_criterion_met`). The same gap on all test
  matches is still logged, but with an unrated match at 0.5 it flatters the
  model: at MS2 it read −0.064 while the rated matches gave +0.018. The training
  summary, the experiment tables and `padel data-report` all lead with the rated
  matches, and the report scores the in-house Elo on the same matches.

---

## Clone and run

Requires **Python 3.11+** and [uv](https://docs.astral.sh/uv/). No API key is
needed: the default `sample` source generates deterministic synthetic matches
offline, so a fresh clone runs the whole system end to end.

```bash
git clone https://github.com/Noah-Rod/padel-predictor.git
cd padel-predictor
cp .env.example .env          # edit only if you use a live source
uv sync --all-extras          # Windows without a C compiler: plain `uv sync` (see below)

# 1. Feature pipeline: load history, then keep it current
uv run padel backfill --start 2025-09-01 --end 2026-09-01
uv run padel feature-pipeline
uv run padel data-report      # counts per season/tier + baselines on the test split

# 2. Training pipeline: train, evaluate, promote to @champion
uv run padel training-pipeline
uv run padel ablation         # retrain without partnership, form, rest in turn
uv run padel training-window  # fit only on the last N months before the test set
uv run padel elo-k            # rebuild the features with other K-factors for the in-house Elo
uv run padel ranking-lag      # rebuild the features with other publication lags for the rankings

# 3. Inference pipeline: predict the upcoming fixtures
uv run padel inference-pipeline
uv run padel monitor          # drift of the inputs, live track record

# Serve it
uv run padel ui                       # UI  on http://localhost:8501
uv run padel serve                    # API on http://localhost:8000/docs
```

A single prediction from the command line:

```bash
uv run padel matchup --team-a "Player 01,Player 02" --team-b "Player 03,Player 04"
```

`make help` lists the same steps as short targets.

### The front end

`ui/app.py` is one Streamlit page with four views:

| View | What it shows |
| --- | --- |
| **Upcoming matches** | Every scheduled match in the horizon with the champion's favourite and its chance. Selecting a row shows the prediction and both pairs' Elo, form, rest and matches together. |
| **Matchup builder** | Any four players and any tier. It starts from a scheduled match, one click from the upcoming table, and keeps that match's date, so the unchanged matchup gives the scheduled prediction and swapping a player answers "what if". |
| **Track record** | The stored predictions scored against the results that came in later: the last prediction before each match, favourite-won rate and log loss per week, next to the provider's Elo on the matches it rates. |
| **Monitoring** | How far each input of the last four weeks moved from what the champion was trained on (PSI per input and for the predictions), its live log loss against its test log loss, and the dates of the newest match and ranking. |

The page loads the champion and the store in its own process and reads them
again after an hour, or on "Reload now". Under the header it says which champion
it serves, up to which match that model was trained, and which build of the code
is running. What it shows is computed in
[`inference/dashboard.py`](src/padel_predictor/inference/dashboard.py) and
[`inference/monitoring.py`](src/padel_predictor/inference/monitoring.py) and
tested there; the pair values come from the same rolling state the features
are built from.

### Monitoring

`padel monitor` runs after every inference run and answers one question: is the
champion still served data like the data it learned from?

| Check | How | Where it shows |
| --- | --- | --- |
| Input drift | Population stability index of each of the six inputs: the matches of the last 28 days plus the scheduled ones being served, against the champion's last year of training matches. Drift counts only above the sampling noise (below) and from 0.1 (moderate) or 0.25 (significant). | Step summary of the inference run (a significant drift is a warning on the run), W&B `monitoring` runs (`psi_<input>`), the Monitoring view |
| Prediction drift | The same index on the favourite's predicted chance, `max(p, 1 − p)`: the side a pair is put on is a hash, so how sure the model is is what can drift. | same |
| Live performance | The stored predictions of the window scored against the results, next to the provider's Elo on the matches it rates; the champion's own predictions next to its log loss on its test set, flagged when 0.05 worse over at least 50 matches. | same, plus the Track record view |
| Freshness | Date of the last finished match and of the newest ranking snapshot. | same |

The reference stops a year back on purpose: the in-house Elo spreads out and
partnership counts grow as history accumulates, so against the first seasons
both would look drifted forever. **Sampling noise** is the other trap: a month
holds about a hundred matches, and the index of a sample that small is about
0.1 with no drift at all. Each input is therefore also compared with what 95 %
of 200 random samples of the reference, of the same size, reach; the Monitoring
view draws that level as a tick on each bar, and only a bar past its tick counts. A drift is a reason for a person to look at the
source, not a retraining trigger: training already runs after every feature run
and promotes only a candidate that beats the champion on unseen matches. What
drift adds is the case where the inputs themselves changed, say a source that
stopped sending ranking points, which retraining would quietly learn instead of
anyone fixing it. Windows and thresholds live under `monitoring` in
[`config/settings.yaml`](config/settings.yaml).

**Which version is live.** The image carries the commit it was built from
(`PADEL_GIT_SHA`); the API's `/health` returns it with the champion's version and
training end, the page shows it under its header, and the deploy workflow fails
if the freshly deployed API reports another commit.

**Windows.** The Hopsworks client depends on `twofish`, which only ships as
source code and needs Microsoft C++ Build Tools to compile. It is therefore an
optional extra: plain `uv sync` installs everything else, and the offline
store, the tests and the live padelapi.org source all run without it. Only
`PADEL_FEATURE_STORE_URI=hopsworks://...` needs `uv sync --extra hopsworks`;
the scheduled workflows and the Docker image install it.

### With Docker

```bash
cp .env.example .env
docker compose up --build            # api + ui
docker compose run --rm pipelines padel backfill --start 2025-09-01 --end 2026-09-01
docker compose run --rm pipelines padel training-pipeline
```

One image, three entrypoints: `padel serve` (the default command), `padel ui`
and any pipeline command. Both servers listen on `PORT` when it is set, as on
Cloud Run.

| Service | URL |
| --- | --- |
| Streamlit UI | http://localhost:8501 |
| API docs | http://localhost:8000/docs |

---

## Configuration

Two separate sources, so no secret is ever committed:

| Where | What | Committed |
| --- | --- | --- |
| [`config/settings.yaml`](config/settings.yaml) | Pipeline behaviour: feature parameters, model hyper-parameters, promotion rules | yes |
| `.env` (see [`.env.example`](.env.example)) | Secrets and environment URIs: API keys, feature store, tracking server | **no** |

In GitHub Actions the same names come from repository **variables** (non-secret,
e.g. `PADEL_FEATURE_STORE_URI`) and **secrets** (`PADEL_API_KEY`,
`HOPSWORKS_API_KEY`, `WANDB_API_KEY`, and `GCP_SA_KEY` only for a `gs://`
store). On Cloud Run the two API keys come from
Secret Manager (`hopsworks-api-key`, `wandb-api-key`), and the deploy workflow
logs in to Google Cloud without a key.

### Going live

The scheduled workflows run on ephemeral runners, so anything written to local
disk is discarded when the job ends. For the pipelines to actually accumulate
state, set the secrets `HOPSWORKS_API_KEY`, `WANDB_API_KEY` and `PADEL_API_KEY`,
and these repository variables:

| Variable | Example |
| --- | --- |
| `PADEL_FEATURE_STORE_URI` | `hopsworks://padel_predictor` (your Hopsworks project) |
| `PADEL_TRACKING` | `wandb` |
| `WANDB_PROJECT` / `WANDB_ENTITY` | `padel-predictor` / your W&B user or team |
| `PADEL_SOURCE` | `http` |
| `PADEL_API_BASE_URL` | `https://padelapi.org/api` |
| `PADEL_API_PLAN` | `paid` (Plus or higher: full archive + ranking history) or `free` |

**What the live source reads.** padelapi.org, tournament by tournament as the
provider recommends: `/tournaments` lists the editions running in the window at
the levels in `ingestion.levels` (Premier Padel and FIP Platinum and Gold), then
`/tournaments/{id}/matches` pages through each main draw. `finished` and
`retired` matches are labelled; walkovers, byes and `not_played` are dropped;
a match counts as a fixture once both pairs are drawn. `/rankings` gives one
weekly snapshot per Monday of the official points and the provider's Elo (top
200 per category). Requests are paced under the plan's per-minute limit, a
`429` waits for `Retry-After`, and a used-up daily quota stops the run with a
clear error that names the `--start` to resume a backfill from. What a run costs is
under "Limits and quotas" below.

**Without a subscription.** `PADEL_API_PLAN=free` runs the same pipeline on the
provider's free tier: the backfill is clamped to the last six months and, as
there is no ranking history, only the current ranking is stored, first seen at
fetch time and joined by the same publication rule as every other snapshot.
Ranking points and the provider baseline are therefore missing for
history and filled in from then on: the numbers get worse, the pipeline does
not break. With no key at all, the default `sample` source runs everything
offline.

The feature workflow does not fall back: without `PADEL_SOURCE`, or with a
`PADEL_FEATURE_STORE_URI` that is not `hopsworks://` or `gs://`, its first step
fails the run, so a green run always means real data reached the hosted store.
The `sample` source is for a local clone and the tests only. The training
workflow still emits a warning when its tracking is local.

### Deploy to Cloud Run

The live app is the Streamlit front end on Cloud Run; the FastAPI service runs
next to it from the same image. Every push to `main` builds that image with the
commit baked in, and once Google Cloud is set up, the deploy workflow pushes it
to Artifact Registry (Cloud Run does not pull from GHCR), deploys both services
pinned to the commit's image and checks that the new API reports that commit.
Until then the workflow only publishes the image to GHCR.

One-time setup, from a shell with `gcloud auth login` done and the two API keys
in `.env`:

```bash
PROJECT_ID=<your-gcp-project> ./deploy/gcp-setup.sh
```

[`deploy/gcp-setup.sh`](deploy/gcp-setup.sh) can be run again safely: it only
creates what is missing. It enables the APIs, creates the Artifact Registry
repository, a `padel-deployer` account for the workflow and a `padel-runtime`
account the services run as, stores `hopsworks-api-key` and `wandb-api-key` in
Secret Manager (readable by `padel-runtime` only), and sets up keyless login
for this repository's workflows (Workload Identity Federation), so no
service-account key exists that could leak. It ends by printing four
`gh variable set` lines:

| Variable | Value |
| --- | --- |
| `GCP_PROJECT_ID` | your project; setting it switches the Cloud Run job on |
| `GCP_REGION` | `europe-west6` (Zurich) unless changed |
| `GCP_WORKLOAD_IDENTITY_PROVIDER` | `projects/<number>/locations/global/workloadIdentityPools/github/providers/padel-predictor` |
| `GCP_DEPLOY_SERVICE_ACCOUNT` | `padel-deployer@<project>.iam.gserviceaccount.com` |

Then run *Actions → Deploy → Run workflow*. Its summary lists the two URLs; the
front end's goes at the top of this README. The services also read
`PADEL_FEATURE_STORE_URI`, `WANDB_PROJECT`, `WANDB_ENTITY` and the other
variables the pipelines use.

| Setting | Front end | API | Why |
| --- | --- | --- | --- |
| Command | `padel ui` | `padel serve` | one image, both listen on Cloud Run's `PORT` |
| Memory, CPU | 2 GiB, 1 | 2 GiB, 1 | the whole history, its features and the Hopsworks client in memory |
| Instances | 0 to 2 (`CLOUD_RUN_MIN_INSTANCES`) | 0 to 2 | nothing is billed while nobody looks; the first visitor waits for a cold start of about a minute, so set 1 while recording the demo |
| Request timeout | 60 min, session affinity | default | Streamlit keeps one websocket per visitor |

A redeploy is the rollback: re-run the Deploy run of an earlier commit. A
revision picked in the Cloud Run console works too, until the next deploy,
which sends the traffic back to the newest revision. A newly promoted champion
needs no redeploy: the front end reads the registry again after an hour, the
API on a new instance or on `POST /reload` (at most once a minute).

### Limits and quotas

What bounds the system, and what a run actually cost. Measured numbers come from
the November 2026 runs; the provider limits are from padelapi.org's docs.

**padelapi.org**

| Limit | Free | Plus (paid) | How the pipeline handles it |
| --- | --- | --- | --- |
| Requests per minute | 10 | 60 | paced to 9 and 55 (`ingestion.requests_per_minute`) |
| Requests per day | 2,000 | 4,000 | a `429` with a long `Retry-After` stops the run cleanly and names the `--start` to resume from |
| Requests per month | 50,000 | 50,000 | a daily run needs about 25 (free) to 60 (paid) |
| Match history | last 6 months | full archive | `PADEL_API_PLAN=free` clamps the backfill to 183 days |
| Ranking history | latest snapshot only | weekly snapshots | free: stored as first seen at fetch time; under the publication rule it never joins onto matches played before it was read |
| Page size | 50 | 50 | every list endpoint is paged |
| Elo list | – | players with 5 rated matches in 12 months | a player off the list has no provider rating; their matches get 0.5 |

**Ranking coverage.** The weekly lists are read to the top 200 (four pages per
list, category and week). Many FIP Platinum and Gold players rank lower, so on
the paid plan every player of the fetched matches who is missing from those
lists is then read from `/players/{id}/rankings`, which returns that player's
weekly official points and Elo for the whole window in one request
(`ingestion.rankings_fill_missing_players`, at most
`rankings_max_player_requests` = 400 players per window). That costs one request
per missing player instead of paging through the full lists every week. A stored
snapshot is rewritten only to fill a value it lacked, keeping its first
publication time. To raise the coverage of history already in the store, re-run
the backfill over it.

Results the free plan hides come back as `hidden_free_plan` and are dropped,
not turned into fixtures; a resource outside the plan answers `402`.

**What a run costs (measured)**

| Run | Requests | Time | Where the time goes |
| --- | --- | --- | --- |
| Daily feature run | about 25 | 5 to 6 min | ranking lists (16 requests), Hopsworks writes |
| Free backfill, 6 months | 188 | 26 min | pacing at 9/min |
| Paid backfill, per year | about 1,100 | about 90 min | weekly ranking snapshots (16 requests each) and Hopsworks writes of 30 s to 3.5 min per chunk; Feb 2025 to Nov 2026 took 2,076 requests and 163 min over two runs |
| Training run | 0 | about 1.5 min | dependency install, reading the features |

These were measured before missing players were read on their own, which adds
one request per player missing from the top-200 lists per window: per daily
run, the players of the fortnight's draws; per 30-day backfill chunk, those of
the month. That has not been measured yet; the feature run's log prints how many
ranking entries were read per player.

Going back to 2023 adds about 2,200 requests and three hours. Run it in ranges
of about a year: each then fits the 120-minute workflow limit and the 4,000
daily requests. Each chunk is upserted, so a range that stops part-way loses
nothing; the error names the `--start` of the first chunk that was not stored.

**GitHub Actions**

| Limit | Value | Why |
| --- | --- | --- |
| Feature workflow timeout | 120 min (`timeout-minutes`) | fits a one-year paid backfill; GitHub's own ceiling is 6 h per job |
| Training / inference / deploy timeout | 45 / 20 / 20 min | a stuck run fails instead of blocking the next one |
| Concurrency | one run per pipeline (`concurrency` groups); feature and training runs queue, a new inference or deploy run cancels the one in progress | two runs must never write the feature store at once; an older inference run or rollout is not worth finishing |
| Minutes | free for this public repository on standard runners | |
| Schedules | can start late under load; GitHub disables them after 60 days without repository activity | every workflow also has `workflow_dispatch` |
| Training trigger | `workflow_run` after a *successful* feature run, plus Monday 05:30 UTC | a failed feature run never retrains |

Every pipeline step pipes through `tee` into the step summary and runs with
`pipefail`, so a failed pipeline fails its run.

**Hopsworks and W&B**

- Hopsworks (serverless): writes go to offline DELTA groups, uploaded directly
  rather than through Kafka. A long session can lose its TLS connection; reads
  and writes log in again and retry three times (5, 20, 60 s). The client is
  `hopsworks` 4.8, and the hosted backend reports 5.2, so the client logs a
  version warning on every login.
- W&B: one run per training and one model version per candidate; nothing in
  this project comes near the free plan's limits.

---

## Repository layout

```
padel-predictor/
├── src/padel_predictor/
│   ├── common/        config, feature store (Hopsworks / Parquet), schemas, features
│   ├── features/      1. ingestion adapters, feature pipeline, backfill
│   ├── training/      2. dataset split, W&B registry, training pipeline
│   ├── inference/     3. predictor, batch pipeline, monitoring, FastAPI app
│   └── cli.py         one command per pipeline
├── ui/                Streamlit front end
├── config/            settings.yaml (no secrets)
├── tests/             unit tests, run in CI on 3.11 and 3.12
├── notebooks/         exploration only — pipelines never import from here
├── docs/              proposal, milestone summaries, architecture diagram
├── .github/workflows/ ci · feature · training · inference · experiments · deploy
├── deploy/            gcp-setup.sh: one-time Google Cloud setup for the deploy workflow
├── Dockerfile · docker-compose.yml
└── pyproject.toml · uv.lock · requirements.txt
```

## Development

```bash
uv run pytest                  # unit tests
uv run ruff check .            # lint
uv run ruff format .           # format
```

CI runs lint, format check and the test suite on Python 3.11 and 3.12, and
builds the Docker image, on every push and pull request.

## Milestones

Tagged in git as they are reached:

| Tag | Milestone | Due |
| --- | --- | --- |
| `ms1` | Project proposal | 01.10.2026 |
| `ms2` | Feature pipeline | 05.11.2026 |
| `ms3` | Training pipeline | 03.12.2026 |
| `ms4` | Live system + video | 10.01.2027 |

```bash
git tag ms2 && git push --tags
```

## Licence

MIT — see [`LICENSE`](LICENSE).
