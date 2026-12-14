output "service_url" {
  description = "Address of the running service"
  value       = google_cloud_run_v2_service.studybot.uri
}

output "image_repository" {
  description = "Where to push images: docker push <this>/studybot:TAG"
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.studybot.repository_id}"
}

output "runtime_service_account" {
  value = google_service_account.runtime.email
}
