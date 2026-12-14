terraform {
  required_version = ">= 1.5"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }

  # State is kept in a local file (terraform.tfstate, ignored by git). It can contain resource
  # details, so it never goes into the repository. To keep it in a Cloud Storage bucket instead,
  # create the bucket by hand and replace this comment with:
  #   backend "gcs" { bucket = "YOUR-BUCKET", prefix = "studybot" }
}

provider "google" {
  project = var.project_id
  region  = var.region

  # The budget API wants a project to bill its quota to.
  user_project_override = true
  billing_project       = var.project_id
}
