# StudyBot on Google Cloud, described in Terraform

`infra/` contains the Cloud Run deployment as code. `scripts/deploy_cloud_run.sh` builds the same
setup with a list of `gcloud` commands; Terraform describes the result, so it can be reviewed in
a pull request, repeated in a new project, and checked by CI.

**Status, stated plainly:** `terraform fmt` and `terraform validate` run in CI on every change.
`terraform plan` and `apply` need credentials for the real project and are run by hand (below);
CI does not do them. The running service was created by the script, not by Terraform, so the
resources must be imported once before Terraform manages them.

## The idea

Terraform works like Kubernetes: you describe what should exist, and it works out the difference
between that and what exists.

| Term | Meaning here |
|---|---|
| **Provider** | The plugin that talks to one platform. `hashicorp/google` knows Cloud Run, Secret Manager, ... |
| **Resource** | One thing that should exist, e.g. `google_cloud_run_v2_service.studybot`. |
| **Variable** | An input (`variables.tf`), filled from `terraform.tfvars` or `-var`. |
| **State** | Terraform's memory of what it created (`terraform.tfstate`). It maps your code to real objects. It can hold details of your project, so it is **never committed** (`infra/.gitignore`). |
| **plan** | Shows what would change, without changing anything. Read it every time. |
| **apply** | Does the changes from the plan. |
| **import** | Tells Terraform "this existing object belongs to that resource", so it does not try to create it a second time. |

## Files

```
infra/
  versions.tf             Terraform and provider versions, provider settings, where state lives
  variables.tf            inputs, each with a description and a default where one makes sense
  main.tf                 the resources (below)
  outputs.tf              service URL, image repository, service account
  terraform.tfvars.example  values to copy to terraform.tfvars (ignored by git)
  .gitignore              state, .terraform/, real tfvars
```

## What `main.tf` creates

- **`google_project_service`**: switches on the APIs (Cloud Run, Artifact Registry, Secret
  Manager, Cloud Build, and Billing Budgets when a budget is asked for). `disable_on_destroy =
  false`, so removing this setup does not switch APIs off for anything else in the project.
- **`google_artifact_registry_repository`**: the Docker repository `studybot` that holds images.
- **`google_service_account` `studybot-run`**: the identity the service runs as. It replaces the
  default compute account, which has broad rights. *Least privilege* means this account can do
  only what the app needs.
- **`google_secret_manager_secret`** (`studybot-llm-key`, and `studybot-langfuse-secret` with
  `enable_tracing`): the *containers* for the secrets. The values are not in Terraform, because
  anything Terraform sets ends up in the state file. Add the value with
  `printf %s "$KEY" | gcloud secrets versions add studybot-llm-key --data-file=-`.
- **`google_secret_manager_secret_iam_member`**: lets the runtime account read exactly those
  secrets (`secretAccessor`), nothing else.
- **`google_cloud_run_v2_service`**: the service. 2 CPUs, 4 GiB, one request at a time per
  instance, 0 to 1 instances (scales to zero when idle, and can never spend more than one
  instance), 120 s timeout, CPU boost while the models load. Non-secret settings become
  environment variables, secrets are injected from Secret Manager.
- **`google_cloud_run_v2_service_iam_member`**: lets anyone call the service (`allUsers` can
  invoke). Needed for a public demo; `allow_public = false` turns it off.
- **`google_billing_budget`** (only if `billing_account_id` is set): a monthly budget of 5 EUR
  with e-mail alerts at 50, 90 and 100 percent. **It only warns; it does not stop spending.** The
  real cap is `max_instance_count = 1`.

## Run it

Install (Homebrew's own `terraform` formula is no longer maintained; use HashiCorp's tap, or
OpenTofu, which reads the same files and is used with `tofu` instead of `terraform`):

```bash
brew tap hashicorp/tap && brew install hashicorp/tap/terraform     # or: brew install opentofu
gcloud auth application-default login      # lets Terraform act as you (a browser window opens)
```

```bash
cd infra
cp terraform.tfvars.example terraform.tfvars    # then set project_id and image
terraform init                                  # downloads the Google provider
terraform fmt -check && terraform validate      # what CI runs
```

The live service has Langfuse tracing on, so set `enable_tracing = true` and `langfuse_public_key`
in `terraform.tfvars` first (the public key is the `LANGFUSE_PUBLIC_KEY` line of your `.env`; it is
not secret). Otherwise `plan` would propose removing tracing.

Import what the script already created (once; replace PROJECT and REGION):

```bash
P=project-4e6edac7-c29a-4701-ac8; R=europe-west3
terraform import google_artifact_registry_repository.studybot projects/$P/locations/$R/repositories/studybot
terraform import google_secret_manager_secret.llm_key projects/$P/secrets/studybot-llm-key
terraform import 'google_secret_manager_secret.langfuse_key[0]' projects/$P/secrets/studybot-langfuse-secret
terraform import google_cloud_run_v2_service.studybot projects/$P/locations/$R/services/studybot
for api in run artifactregistry secretmanager cloudbuild; do
  terraform import "google_project_service.apis[\"$api.googleapis.com\"]" $P/$api.googleapis.com
done
```

Then:

```bash
terraform plan
```

Read the plan. Expect these differences, and no others: the new service account and its secret
permission are *created*; the Cloud Run service is *changed in place* (it will run as
`studybot-run`; any environment variable the script set that is not in `variables.tf` is
removed). A plan that wants to **destroy** the service or the secret means an import is missing:
stop and fix that before applying. Only run `terraform apply` when the plan matches what you
expect.

State is stored in `infra/terraform.tfstate` on your computer (ignored by git). Losing it means
re-importing. Moving it to a Cloud Storage bucket is described in the comment in `versions.tf`.

## Limits

- CI validates but does not plan or apply; a wrong value that is syntactically valid (a mistyped
  project) is only caught by `plan`.
- Secrets values and the image build stay outside Terraform on purpose.
- This describes one environment. There is no staging copy.
