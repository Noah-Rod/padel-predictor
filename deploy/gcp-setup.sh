#!/usr/bin/env bash
# One-time Google Cloud setup for .github/workflows/deploy.yml.
#
#   gcloud auth login
#   PROJECT_ID=<your-project> ./deploy/gcp-setup.sh
#
# PROJECT_ID and REGION default to GCP_PROJECT_ID and GCP_REGION from .env.
#
# What it creates, each only if it is missing (so it is safe to run again):
#   * the Cloud Run, Artifact Registry, Secret Manager and IAM APIs
#   * a Docker repository in Artifact Registry (Cloud Run cannot pull from GHCR)
#   * padel-deployer: the identity of the deploy workflow; pushes images and
#     deploys the two services
#   * padel-runtime: the identity the services run as; reads the two API keys
#   * the secrets hopsworks-api-key and wandb-api-key, filled from the
#     environment or .env (HOPSWORKS_API_KEY, WANDB_API_KEY)
#   * keyless login for this repository's workflows (Workload Identity
#     Federation): no service-account key exists that could leak
#
# At the end it prints the repository variables to set (`gh variable set ...`).
# The project needs billing enabled (the course's Google Cloud credits do).
set -euo pipefail

# A value from the local .env (never committed), without running the file.
dotenv() { [ -f .env ] && sed -n "s/^$1=//p" .env | tail -n 1 || true; }

PROJECT_ID="${PROJECT_ID:-$(dotenv GCP_PROJECT_ID)}"
PROJECT_ID="${PROJECT_ID:?set PROJECT_ID (or GCP_PROJECT_ID in .env) to your Google Cloud project id}"
REGION="${REGION:-$(dotenv GCP_REGION)}"
REGION="${REGION:-europe-west6}"
REPOSITORY="${REPOSITORY:-padel-predictor}"
GITHUB_REPOSITORY="${GITHUB_REPOSITORY:-Noah-Rod/padel-predictor}"
POOL="${POOL:-github}"
PROVIDER="${PROVIDER:-padel-predictor}"
HOPSWORKS_API_KEY="${HOPSWORKS_API_KEY:-$(dotenv HOPSWORKS_API_KEY)}"
WANDB_API_KEY="${WANDB_API_KEY:-$(dotenv WANDB_API_KEY)}"

deployer="padel-deployer@${PROJECT_ID}.iam.gserviceaccount.com"
runtime="padel-runtime@${PROJECT_ID}.iam.gserviceaccount.com"

step() { printf '\n== %s\n' "$*"; }
exists() { "$@" >/dev/null 2>&1; }
# A service account just created takes a while to be visible to IAM: retry.
retry() {
  local attempt
  for attempt in 1 2 3 4 5 6; do
    if "$@"; then return 0; fi
    echo "  not yet (attempt ${attempt}), retrying in $((attempt * 10)) s" >&2
    sleep $((attempt * 10))
  done
  "$@"
}

step "Project ${PROJECT_ID}, region ${REGION}"
gcloud config set project "$PROJECT_ID" >/dev/null
gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
  secretmanager.googleapis.com iam.googleapis.com iamcredentials.googleapis.com \
  sts.googleapis.com

step "Artifact Registry repository ${REPOSITORY}"
if ! exists gcloud artifacts repositories describe "$REPOSITORY" --location "$REGION"; then
  gcloud artifacts repositories create "$REPOSITORY" --repository-format docker \
    --location "$REGION" --description "Padel Predictor images"
fi

step "Service accounts"
for account in padel-deployer padel-runtime; do
  if ! exists gcloud iam service-accounts describe "${account}@${PROJECT_ID}.iam.gserviceaccount.com"; then
    gcloud iam service-accounts create "$account" --display-name "Padel Predictor ${account#padel-}"
  fi
done
# The deployer pushes images and deploys services that run as padel-runtime.
for role in roles/run.admin roles/artifactregistry.writer; do
  retry gcloud projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:${deployer}" \
    --role "$role" --condition None --quiet >/dev/null
done
retry gcloud iam service-accounts add-iam-policy-binding "$runtime" \
  --member "serviceAccount:${deployer}" --role roles/iam.serviceAccountUser --quiet >/dev/null

step "Secrets"
secret() {
  local name="$1" value="$2"
  if ! exists gcloud secrets describe "$name"; then
    gcloud secrets create "$name" --replication-policy automatic
  fi
  if [ -n "$value" ]; then
    printf '%s' "$value" | gcloud secrets versions add "$name" --data-file=- >/dev/null
    echo "${name}: new version stored"
  elif ! exists gcloud secrets versions describe latest --secret "$name"; then
    echo "WARNING: ${name} has no value yet; the services cannot start without it." >&2
    echo "         Rerun with it set in the environment or in .env." >&2
  fi
  # The services read the key; nothing else gets access.
  retry gcloud secrets add-iam-policy-binding "$name" --member "serviceAccount:${runtime}" \
    --role roles/secretmanager.secretAccessor --quiet >/dev/null
}
secret hopsworks-api-key "${HOPSWORKS_API_KEY:-}"
secret wandb-api-key "${WANDB_API_KEY:-}"

step "Keyless login for ${GITHUB_REPOSITORY}"
if ! exists gcloud iam workload-identity-pools describe "$POOL" --location global; then
  gcloud iam workload-identity-pools create "$POOL" --location global \
    --display-name "GitHub Actions"
fi
if ! exists gcloud iam workload-identity-pools providers describe "$PROVIDER" \
  --workload-identity-pool "$POOL" --location global; then
  # Only tokens issued to workflows of this one repository are accepted.
  gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" \
    --location global --workload-identity-pool "$POOL" \
    --display-name "padel-predictor workflows" \
    --issuer-uri "https://token.actions.githubusercontent.com" \
    --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository" \
    --attribute-condition "assertion.repository == '${GITHUB_REPOSITORY}'"
fi
number="$(gcloud projects describe "$PROJECT_ID" --format 'value(projectNumber)')"
pool="projects/${number}/locations/global/workloadIdentityPools/${POOL}"
retry gcloud iam service-accounts add-iam-policy-binding "$deployer" \
  --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/${pool}/attribute.repository/${GITHUB_REPOSITORY}" \
  --quiet >/dev/null

cat <<EOF

Done. Set these repository variables (Settings > Secrets and variables >
Actions > Variables), or with the GitHub CLI:

  gh variable set GCP_PROJECT_ID --body "${PROJECT_ID}"
  gh variable set GCP_REGION --body "${REGION}"
  gh variable set GCP_WORKLOAD_IDENTITY_PROVIDER --body "${pool}/providers/${PROVIDER}"
  gh variable set GCP_DEPLOY_SERVICE_ACCOUNT --body "${deployer}"

Then run the Deploy workflow (Actions > Deploy > Run workflow). Its summary
lists the URLs of the front end and of the API.
EOF
