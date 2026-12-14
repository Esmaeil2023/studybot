{{/* Small named snippets reused by the templates. */}}

{{/* Name of every object: the release name, e.g. "studybot". */}}
{{- define "studybot.fullname" -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{/* Labels that never change for this release: the Deployment finds its pods with them. */}}
{{- define "studybot.selectorLabels" -}}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{/* All labels: the selector labels plus information for people and tools. */}}
{{- define "studybot.labels" -}}
{{ include "studybot.selectorLabels" . }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
{{- end -}}
