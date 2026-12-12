#!/usr/bin/env bash
# Deploy StudyBot to Google Cloud Run. Run from the project folder:
#
#   scripts/deploy_cloud_run.sh YOUR_PROJECT_ID [region]
#
# What it does, in order (it asks before the first step that can cost money):
#   1. enables the three Google services it needs
#   2. builds the image IN Google's cloud (no Docker needed on your Mac)
#   3. stores your API key from .env in Secret Manager (never in the image, never printed)
#   4. deploys one small instance with a request limit, and prints the URL
#
# Needs: the gcloud CLI, `gcloud auth login` done, billing enabled on the project, and
# data/processed/chunks.jsonl (make chunks) and .env with LLM_API_KEY=...
set -euo pipefail

PROJECT="${1:?usage: scripts/deploy_cloud_run.sh PROJECT_ID [region]}"
REGION="${2:-europe-west3}"
REPO="studybot"
SERVICE="studybot"
SECRET="studybot-llm-key"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/studybot:$(date +%Y%m%d-%H%M)"

command -v gcloud >/dev/null || { echo "gcloud is not installed: brew install --cask google-cloud-sdk"; exit 1; }
[ -f data/processed/chunks.jsonl ] || { echo "data/processed/chunks.jsonl is missing: run make chunks"; exit 1; }
[ -f Dockerfile ] || { echo "run this from the project folder"; exit 1; }
if grep -qE '^STUDYBOT_PROVIDER=openai' .env 2>/dev/null; then KEYVAR='STUDYBOT_LLM_API_KEY'; else KEYVAR='(LLM_API_KEY|ANTHROPIC_API_KEY)'; fi
KEY="$(grep -E "^${KEYVAR}=" .env 2>/dev/null | head -1 | cut -d= -f2- | tr -d "\"' " || true)"
[ -n "$KEY" ] || { echo ".env has no LLM_API_KEY=..."; exit 1; }

echo "Project: ${PROJECT}   Region: ${REGION}"
echo "This will use Google Cloud services (Cloud Build, Artifact Registry, Secret Manager,"
echo "Cloud Run). Small free allowances exist, but billing must be enabled on the project."
read -r -p "Continue? [y/N] " answer
[ "$answer" = "y" ] || { echo "stopped"; exit 0; }

gcloud config set project "$PROJECT"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
  secretmanager.googleapis.com cloudbuild.googleapis.com

gcloud artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1 ||
  gcloud artifacts repositories create "$REPO" --repository-format=docker --location "$REGION"

echo "Building the image in Google's cloud (10-25 minutes, mostly downloading the models)..."
gcloud builds submit --tag "$IMAGE" --timeout 45m .

# The key goes from .env to Secret Manager through a pipe: it is never printed or stored in
# shell history.
if gcloud secrets describe "$SECRET" >/dev/null 2>&1; then
  printf %s "$KEY" | gcloud secrets versions add "$SECRET" --data-file=-
else
  printf %s "$KEY" | gcloud secrets create "$SECRET" --replication-policy=automatic --data-file=-
fi
NUMBER="$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')"
gcloud secrets add-iam-policy-binding "$SECRET" \
  --member="serviceAccount:${NUMBER}-compute@developer.gserviceaccount.com" \
  --role="roles/secretmanager.secretAccessor" >/dev/null

PROVIDER_VARS=""
if [ "$KEYVAR" = "STUDYBOT_LLM_API_KEY" ]; then
  for v in STUDYBOT_PROVIDER STUDYBOT_LLM_BASE_URL STUDYBOT_LLM; do
    val="$(grep -E "^${v}=" .env | head -1 | cut -d= -f2- | tr -d "\"' ")"
    PROVIDER_VARS="${PROVIDER_VARS},${v}=${val}"
  done
fi

# Optional tracing: the Langfuse secret key goes to Secret Manager like the model key; the public
# key and the address are not secret.
TRACING_VARS=""
TRACING_SECRETS=""
LF_SECRET_VALUE="$(grep -E '^LANGFUSE_SECRET_KEY=' .env 2>/dev/null | head -1 | cut -d= -f2- | tr -d "\"' " || true)"
LF_PUBLIC="$(grep -E '^LANGFUSE_PUBLIC_KEY=' .env 2>/dev/null | head -1 | cut -d= -f2- | tr -d "\"' " || true)"
LF_URL="$(grep -E '^LANGFUSE_BASE_URL=' .env 2>/dev/null | head -1 | cut -d= -f2- | tr -d "\"' " || true)"
if [ -n "$LF_SECRET_VALUE" ] && [ -n "$LF_PUBLIC" ]; then
  LF_SECRET="studybot-langfuse-secret"
  if gcloud secrets describe "$LF_SECRET" >/dev/null 2>&1; then
    printf %s "$LF_SECRET_VALUE" | gcloud secrets versions add "$LF_SECRET" --data-file=-
  else
    printf %s "$LF_SECRET_VALUE" | gcloud secrets create "$LF_SECRET" --replication-policy=automatic --data-file=-
  fi
  gcloud secrets add-iam-policy-binding "$LF_SECRET" \
    --member="serviceAccount:${NUMBER}-compute@developer.gserviceaccount.com" \
    --role="roles/secretmanager.secretAccessor" >/dev/null
  TRACING_SECRETS=",LANGFUSE_SECRET_KEY=${LF_SECRET}:latest"
  TRACING_VARS=",LANGFUSE_PUBLIC_KEY=${LF_PUBLIC},LANGFUSE_BASE_URL=${LF_URL:-https://cloud.langfuse.com}"
  echo "Tracing: on (Langfuse)"
else
  echo "Tracing: off (no LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY in .env)"
fi

# --max-instances 1 and --concurrency 1 bound what a stranger can spend; STUDYBOT_RATE is the
# per-visitor limit per minute.
gcloud run deploy "$SERVICE" --image "$IMAGE" --region "$REGION" \
  --memory 4Gi --cpu 2 --cpu-boost --concurrency 1 --max-instances 1 --timeout 120 \
  --min-instances 0 \
  --set-secrets "LLM_API_KEY=${SECRET}:latest${TRACING_SECRETS}" \
  --set-env-vars "STUDYBOT_RATE=10${PROVIDER_VARS}${TRACING_VARS}" \
  --allow-unauthenticated

echo
echo "Live URL:"
gcloud run services describe "$SERVICE" --region "$REGION" --format='value(status.url)'
echo "The first visit after idle takes about a minute (the models load)."
echo "To take it offline: gcloud run services delete $SERVICE --region $REGION"
