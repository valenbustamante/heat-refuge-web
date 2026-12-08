#!/usr/bin/env bash
# Deploy Heat Refuge Project to Google Cloud Run. Safe to run again; each run ships a new revision.
#
#   ./deploy.sh                         uses the active gcloud project
#   PROJECT_ID=my-project ./deploy.sh   or pick one explicitly
#
# Needs: gcloud (logged in with `gcloud auth login`) and a project with billing enabled.
# Docker is not needed: Cloud Build builds the Dockerfile in the cloud.
set -euo pipefail
cd "$(dirname "$0")"

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-heat-refuge-lab}"
[ -n "$PROJECT_ID" ] || { echo "Set PROJECT_ID or run: gcloud config set project <id>"; exit 1; }
echo "Deploying $SERVICE to project $PROJECT_ID ($REGION)"

# 1. APIs used by a source deploy.
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  --project "$PROJECT_ID"

# 2. Repository that holds the built images (gcloud's default name for source deploys).
gcloud artifacts repositories describe cloud-run-source-deploy --location "$REGION" --project "$PROJECT_ID" \
  >/dev/null 2>&1 || gcloud artifacts repositories create cloud-run-source-deploy \
  --repository-format docker --location "$REGION" --project "$PROJECT_ID" \
  --description "Images built by gcloud run deploy --source"

# 3. Newer projects build with the Compute Engine default service account, which needs this role.
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format 'value(projectNumber)')"
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member "serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" \
  --role roles/run.builder --condition None --quiet >/dev/null

# 4. Build and deploy. Segmenting one photo peaks at ~3.3 GiB (one at a time, see server.py), hence 4 GiB.
#    One CPU -> one PyTorch thread; at most 4 requests share an instance before Cloud Run adds another.
gcloud run deploy "$SERVICE" --source . --project "$PROJECT_ID" --region "$REGION" \
  --memory 4Gi --cpu 1 --cpu-boost --concurrency 4 --timeout 120 \
  --min-instances 0 --max-instances 3 \
  --set-env-vars TORCH_THREADS=1 \
  --allow-unauthenticated --quiet

URL="$(gcloud run services describe "$SERVICE" --project "$PROJECT_ID" --region "$REGION" --format 'value(status.url)')"
echo
echo "Live at: $URL"
curl -fsS "$URL/api/health" && echo
