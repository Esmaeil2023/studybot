# Everything the Cloud Run deployment needs, as code. The deploy script (scripts/deploy_cloud_run.sh)
# builds the same setup with gcloud commands; this describes it so it can be reviewed, repeated
# and checked. Secret VALUES are not in here: Terraform creates the empty secret, the value is
# added with `gcloud secrets versions add`, so it never lands in the state file.

data "google_project" "this" {
  project_id = var.project_id
}

locals {
  apis = concat(
    [
      "run.googleapis.com",
      "artifactregistry.googleapis.com",
      "secretmanager.googleapis.com",
      "cloudbuild.googleapis.com",
    ],
    var.billing_account_id == null ? [] : ["billingbudgets.googleapis.com"],
  )

  # Plain settings -> environment variables
  plain_env = merge(
    { STUDYBOT_RATE = tostring(var.rate_per_minute) },
    var.model_settings,
    var.enable_tracing ? {
      LANGFUSE_PUBLIC_KEY = var.langfuse_public_key
      LANGFUSE_BASE_URL   = var.langfuse_base_url
    } : {},
  )

  # environment variable name -> secret that fills it
  secret_env = merge(
    { LLM_API_KEY = google_secret_manager_secret.llm_key.secret_id },
    var.enable_tracing ? { LANGFUSE_SECRET_KEY = google_secret_manager_secret.langfuse_key[0].secret_id } : {},
  )
}

# ---- services (APIs) the project needs
resource "google_project_service" "apis" {
  for_each = toset(local.apis)

  service            = each.value
  disable_on_destroy = false # destroying this setup must not switch APIs off for other things
}

# ---- Artifact Registry: where the image is stored
resource "google_artifact_registry_repository" "studybot" {
  repository_id = "studybot"
  location      = var.region
  format        = "DOCKER"
  description   = "StudyBot container images"

  depends_on = [google_project_service.apis]
}

# ---- the identity the service runs as (least privilege)
# Not the default compute account, which has broad rights. This one can read exactly the secrets
# listed below and nothing else; Cloud Run writes logs through its own agent.
resource "google_service_account" "runtime" {
  account_id   = "studybot-run"
  display_name = "StudyBot Cloud Run runtime"
}

# ---- secrets (empty containers; add a version with gcloud, see docs/terraform.md)
resource "google_secret_manager_secret" "llm_key" {
  secret_id = "studybot-llm-key"

  replication {
    auto {}
  }

  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret" "langfuse_key" {
  count = var.enable_tracing ? 1 : 0

  secret_id = "studybot-langfuse-secret"

  replication {
    auto {}
  }

  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret_iam_member" "runtime_reads" {
  for_each = local.secret_env

  secret_id = each.value
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.runtime.email}"
}

# ---- the service
resource "google_cloud_run_v2_service" "studybot" {
  name     = var.service_name
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"

  deletion_protection = false # a demo: `terraform destroy` should be able to remove it

  template {
    service_account                  = google_service_account.runtime.email
    timeout                          = "120s"
    max_instance_request_concurrency = 1 # the app handles one request at a time

    # Scale to zero when idle (no cost), and never more than one instance: this bounds what a
    # stranger can spend.
    scaling {
      min_instance_count = 0
      max_instance_count = 1
    }

    containers {
      image = var.image

      ports {
        container_port = 8080
      }

      resources {
        limits = {
          cpu    = "2"
          memory = "4Gi" # the two models need about 3.5 GB
        }
        cpu_idle          = true # CPU only while a request is being handled
        startup_cpu_boost = true # extra CPU while the models load
      }

      dynamic "env" {
        for_each = local.plain_env
        content {
          name  = env.key
          value = env.value
        }
      }

      dynamic "env" {
        for_each = local.secret_env
        content {
          name = env.key
          value_source {
            secret_key_ref {
              secret  = env.value
              version = "latest"
            }
          }
        }
      }
    }
  }

  depends_on = [
    google_project_service.apis,
    google_secret_manager_secret_iam_member.runtime_reads,
  ]
}

# ---- who may call it
resource "google_cloud_run_v2_service_iam_member" "public" {
  count = var.allow_public ? 1 : 0

  name     = google_cloud_run_v2_service.studybot.name
  location = google_cloud_run_v2_service.studybot.location
  role     = "roles/run.invoker"
  member   = "allUsers"
}

# ---- budget alert. It only SENDS E-MAILS (to the billing account's admins); it does not stop
# spending. The real cap is max_instance_count = 1 above.
resource "google_billing_budget" "guard" {
  count = var.billing_account_id == null ? 0 : 1

  billing_account = var.billing_account_id
  display_name    = "studybot ${var.budget_eur} ${var.budget_currency} per month"

  budget_filter {
    projects = ["projects/${data.google_project.this.number}"]
  }

  amount {
    specified_amount {
      currency_code = var.budget_currency
      units         = tostring(var.budget_eur)
    }
  }

  threshold_rules {
    threshold_percent = 0.5
  }
  threshold_rules {
    threshold_percent = 0.9
  }
  threshold_rules {
    threshold_percent = 1.0
  }

  depends_on = [google_project_service.apis]
}
