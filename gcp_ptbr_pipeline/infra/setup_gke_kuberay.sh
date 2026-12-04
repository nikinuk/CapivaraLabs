#!/usr/bin/env bash
# Provisionamento completo de GCS + Artifact Registry + GKE + KubeRay para DataTrove PT-BR.
# Suporta CLUSTER_PROFILE=demo (20M tokens, ~US$ 1) ou CLUSTER_PROFILE=completo (20B tokens).
# Execute no GCP Cloud Shell ou terminal Linux/macOS com gcloud, kubectl e helm autenticados.
set -euo pipefail

# === AJUSTE ESTAS VARIÁVEIS ANTES DE EXECUTAR ===
export PROJECT_ID="${PROJECT_ID:-seu-projeto-gcp}"
export REGION="${REGION:-us-central1}"
export ZONE="${ZONE:-us-central1-a}"
export BUCKET_NAME="${BUCKET_NAME:-capivara-labs-datatrove}"
export CLUSTER_PROFILE="${CLUSTER_PROFILE:-demo}"  # "demo" | "completo"
export CLUSTER_NAME="${CLUSTER_NAME:-datatrove-ptbr-${CLUSTER_PROFILE}}"
export REPO_NAME="datatrove"
export IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/datatrove-ptbr:latest"
export GSA_NAME="datatrove-gcs-sa"
export NAMESPACE="datatrove"
export KSA_NAME="datatrove-ksa"
export HF_TOKEN="${HF_TOKEN:-}"  # Recomendado para evitar HTTP 429 no HF Hub

if [[ "${CLUSTER_PROFILE}" == "demo" ]]; then
  HEAD_MACHINE="n2-standard-4"
  SPOT_MACHINE="n2-standard-8"
  SPOT_MAX_NODES=2
  HIGHMEM_MACHINE="n2-highmem-8"
  LOCAL_SSD_FLAG=""
  RAY_MANIFEST="gcp_ptbr_pipeline/infra/raycluster-demo.yaml"
else
  HEAD_MACHINE="n2-standard-8"
  SPOT_MACHINE="n2-standard-32"
  SPOT_MAX_NODES=16
  HIGHMEM_MACHINE="n2-highmem-16"
  LOCAL_SSD_FLAG="--ephemeral-storage-local-ssd=count=1"
  RAY_MANIFEST="gcp_ptbr_pipeline/infra/raycluster.yaml"
fi

echo "=== Provisionando perfil '${CLUSTER_PROFILE}' (${CLUSTER_NAME} em ${ZONE}) ==="
gcloud config set project "${PROJECT_ID}"

echo "1) Habilitando APIs necessárias..."
gcloud services enable \
  container.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  storage.googleapis.com \
  iam.googleapis.com

echo "2) Criando bucket GCS na mesma região do cluster (${REGION})..."
gcloud storage buckets create "gs://${BUCKET_NAME}" \
  --location="${REGION}" \
  --uniform-bucket-level-access || true

echo "3) Criando Artifact Registry e fazendo build da imagem Docker via Cloud Build..."
gcloud artifacts repositories create "${REPO_NAME}" \
  --repository-format=docker \
  --location="${REGION}" || true

gcloud builds submit \
  --config gcp_ptbr_pipeline/infra/cloudbuild.yaml \
  --substitutions="_IMAGE_URI=${IMAGE_URI}" \
  .

echo "4) Criando cluster GKE (pool head=${HEAD_MACHINE}) com Workload Identity..."
gcloud container clusters create "${CLUSTER_NAME}" \
  --zone="${ZONE}" \
  --machine-type="${HEAD_MACHINE}" \
  --num-nodes=1 \
  --node-labels="pool=head" \
  --workload-pool="${PROJECT_ID}.svc.id.goog" \
  --release-channel=regular

echo "5) Criando node pool Spot (${SPOT_MACHINE}, autoscaling 0..${SPOT_MAX_NODES})..."
# shellcheck disable=SC2086
gcloud container node-pools create cpu-spot \
  --cluster="${CLUSTER_NAME}" \
  --zone="${ZONE}" \
  --machine-type="${SPOT_MACHINE}" \
  --spot \
  --enable-autoscaling --min-nodes=0 --max-nodes="${SPOT_MAX_NODES}" \
  --num-nodes=0 \
  ${LOCAL_SSD_FLAG} \
  --node-labels="pool=cpu-spot"

echo "6) Criando node pool High-Memory On-Demand (${HIGHMEM_MACHINE}, autoscaling 0..1)..."
# shellcheck disable=SC2086
gcloud container node-pools create highmem \
  --cluster="${CLUSTER_NAME}" \
  --zone="${ZONE}" \
  --machine-type="${HIGHMEM_MACHINE}" \
  --enable-autoscaling --min-nodes=0 --max-nodes=1 \
  --num-nodes=0 \
  ${LOCAL_SSD_FLAG} \
  --node-labels="pool=highmem" \
  --node-taints="workload=highmem:NoSchedule"

gcloud container clusters get-credentials "${CLUSTER_NAME}" --zone="${ZONE}"

echo "7) Configurando Workload Identity (GSA -> KSA) para acesso sem chaves ao GCS..."
gcloud iam service-accounts create "${GSA_NAME}" \
  --display-name="DataTrove GCS Worker" || true

GSA_EMAIL="${GSA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
gcloud storage buckets add-iam-policy-binding "gs://${BUCKET_NAME}" \
  --member="serviceAccount:${GSA_EMAIL}" \
  --role="roles/storage.objectAdmin"

kubectl create namespace "${NAMESPACE}" --dry-run=client -o yaml | kubectl apply -f -
kubectl create serviceaccount "${KSA_NAME}" -n "${NAMESPACE}" --dry-run=client -o yaml | kubectl apply -f -

gcloud iam service-accounts add-iam-policy-binding "${GSA_EMAIL}" \
  --role="roles/iam.workloadIdentityUser" \
  --member="serviceAccount:${PROJECT_ID}.svc.id.goog[${NAMESPACE}/${KSA_NAME}]"

kubectl annotate serviceaccount "${KSA_NAME}" -n "${NAMESPACE}" \
  "iam.gke.io/gcp-service-account=${GSA_EMAIL}" --overwrite

if [[ -n "${HF_TOKEN}" ]]; then
  kubectl create secret generic hf-secret -n "${NAMESPACE}" \
    --from-literal=HF_TOKEN="${HF_TOKEN}" \
    --dry-run=client -o yaml | kubectl apply -f -
fi

echo "8) Instalando KubeRay Operator via Helm..."
helm repo add kuberay https://ray-project.github.io/kuberay-helm/
helm repo update
helm upgrade --install kuberay-operator kuberay/kuberay-operator \
  --version 1.2.2 \
  --namespace kuberay-system \
  --create-namespace

echo "9) Aplicando ${RAY_MANIFEST}..."
sed -e "s|REGION-docker.pkg.dev/PROJECT_ID/datatrove/datatrove-ptbr:latest|${IMAGE_URI}|g" \
    -e "s|BUCKET_NAME|${BUCKET_NAME}|g" \
    "${RAY_MANIFEST}" | kubectl apply -f -

echo "Pronto! Acompanhe os pods com: kubectl get pods -n ${NAMESPACE} -w"
