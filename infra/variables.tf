variable "project_id" {
  description = "Google Cloud project ID, e.g. project-4e6edac7-c29a-4701-ac8"
  type        = string
}

variable "region" {
  description = "Region of Cloud Run and Artifact Registry"
  type        = string
  default     = "europe-west3"
}

variable "image" {
  description = "Full image path to run, e.g. europe-west3-docker.pkg.dev/PROJECT/studybot/studybot:20261213-1200. The image is built outside Terraform (gcloud builds submit), so it is an input."
  type        = string
}

variable "service_name" {
  description = "Name of the Cloud Run service"
  type        = string
  default     = "studybot"
}

variable "allow_public" {
  description = "Let anyone on the internet call the service (a public demo). false: only people with IAM access."
  type        = bool
  default     = true
}

variable "rate_per_minute" {
  description = "Maximum /ask calls per minute and visitor (STUDYBOT_RATE)"
  type        = number
  default     = 10
}

variable "model_settings" {
  description = "Non-secret settings of the answering model, passed as environment variables"
  type        = map(string)
  default = {
    STUDYBOT_PROVIDER     = "openai"
    STUDYBOT_LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
    STUDYBOT_LLM          = "gemini-3.5-flash-lite"
  }
}

variable "enable_tracing" {
  description = "Send traces and feedback scores to Langfuse (needs the public key below and a secret version)"
  type        = bool
  default     = false
}

variable "langfuse_public_key" {
  description = "Langfuse public key (pk-lf-...). Not secret; the secret key lives in Secret Manager."
  type        = string
  default     = ""
}

variable "langfuse_base_url" {
  description = "Langfuse address (EU cloud by default)"
  type        = string
  default     = "https://cloud.langfuse.com"
}

variable "billing_account_id" {
  description = "Billing account ID (e.g. 012345-6789AB-CDEF01) to create the budget alert on. null: no budget is created."
  type        = string
  default     = null
}

variable "budget_eur" {
  description = "Monthly budget in the billing account's currency; alerts go out at 50, 90 and 100 percent"
  type        = number
  default     = 5
}

variable "budget_currency" {
  description = "Must match the billing account's currency"
  type        = string
  default     = "EUR"
}
