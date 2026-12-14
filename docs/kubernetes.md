# StudyBot on Kubernetes

StudyBot runs on a local Kubernetes cluster ([kind](https://kind.sigs.k8s.io/)), installed with a
Helm chart in `deploy/helm/studybot`. The GitHub Actions workflow `kubernetes`
(`.github/workflows/k8s.yml`) does the same on every change to the image or the chart and asks
five questions through the cluster, so the chart is tested, not just written.

Cloud Run (see the README) stays the public demo. This setup shows the same image running on
Kubernetes, the platform most companies use to run containers on their own machines or clouds.

## The idea in five sentences

1. A **container image** is the app plus everything it needs (Python, libraries, the two models,
   the chunks), packed into one file. `docker build` makes it.
2. **Kubernetes** runs containers on a group of machines (a **cluster**; each machine is a
   **node**) and keeps them in the state you describe: "one copy of StudyBot, with 4 GB of RAM,
   restart it if it stops answering".
3. You describe that state in **manifests** (YAML files). You never say "start this"; you say
   "this should exist", and Kubernetes keeps working until it does. That is called *declarative*.
4. **kind** ("Kubernetes in Docker") makes a whole cluster inside one Docker container on your
   laptop. Free and throw-away: `kind delete cluster` and it is gone.
5. **Helm** packages the manifests as a **chart**: templates with placeholders plus a
   `values.yaml` that fills them. One command installs everything; the installed copy is a
   **release**.

## What is in the chart

```
deploy/helm/studybot/
  Chart.yaml               name and version of the chart
  values.yaml              all settings, with comments (image, config, resources, probes, ...)
  templates/
    _helpers.tpl           shared snippets: object name and labels
    configmap.yaml         non-secret settings  -> environment variables
    secret.yaml            optional; normally the Secret is created by hand
    deployment.yaml        the pods: image, env, probes, resources, security
    service.yaml           stable address in front of the pods
    hpa.yaml               optional autoscaler (off by default)
    NOTES.txt              what `helm install` prints afterwards
```

### Deployment (`deployment.yaml`)

The heart of the chart. It says: keep `replicaCount` pods of the image `studybot:local` running.

- Kubernetes does not manage pods directly: the Deployment creates a **ReplicaSet**, and the
  ReplicaSet creates the **pods**. If a pod dies or is deleted, the ReplicaSet notices that one is
  missing and makes a new one. That is the "self-healing" the CI job checks.
- A new image or new settings make a new ReplicaSet; the old pods are replaced step by step (a
  **rolling update**), so the service does not go down.
- The update strategy is `maxSurge: 0, maxUnavailable: 1`: the old pod is stopped before the new one
  starts. The default (start the new pod first) needs room for two pods at once; on a laptop
  cluster that is the first thing to fail, because each pod requests 3 GiB and the new one stays
  `Pending` ("Insufficient memory"). The price is about a minute of downtime during an upgrade.
- The `checksum/config` annotation is a hash of the ConfigMap. When a setting changes, the hash
  changes, the pod template changes, and `helm upgrade` therefore restarts the pods. Without it,
  pods would keep the old environment variables.
- `envFrom` turns every key of the ConfigMap and of the Secret into an environment variable,
  exactly the variables the app already reads (see the docstring of `src/studybot/api.py`).

### Probes: how Kubernetes knows the app is fine

All three call `GET /health`. StudyBot loads both models before uvicorn opens its port, so the
port answering already means "ready".

| Probe | Question it asks | If it fails |
|---|---|---|
| startup | "Has it finished starting?" Tried every 5 s, up to 60 times (5 minutes). | After 5 minutes: restart. The other two probes wait until this one passes. |
| readiness | "Can it take requests now?" | The Service stops sending it traffic. The pod keeps running. |
| liveness | "Is it still alive?" | Kubernetes kills and restarts the container. |

Why a separate startup probe: loading the models takes 30 to 90 seconds. A liveness probe alone
would need a long delay for every check, or it would kill the pod while it is still loading.

### Resources: requests and limits

```yaml
requests: {cpu: "1", memory: 3Gi}    # reserved; the pod is only placed on a node that has this
limits:   {cpu: "4", memory: 4Gi}    # ceiling
```

- **Memory limit**: above 4 GiB the container is killed (`OOMKilled` in `kubectl describe pod`).
  The two models need about 3.5 GB, which is why Cloud Run also uses 4 GiB.
- **CPU limit**: above the limit the container is slowed down (throttled), never killed. Measured
  here: one question takes about 57 s with a limit of 2 CPUs and about 26 s with 4. The search
  model and the reranker run on the CPU only (a Linux container cannot use the Mac's GPU), so the
  work is compute-bound and the time falls almost in step with the CPUs. The default is therefore 4.
- **Requests** decide placement: with 3 GiB requested, a node with 8 GB fits two pods, not three.
  A pod that fits nowhere stays `Pending`.

### Service (`service.yaml`)

Pods get a new IP address every time they are recreated. The Service is a fixed name
(`studybot`) and port (80) that always points at the current pods. It finds them by their labels
(`app.kubernetes.io/name` and `app.kubernetes.io/instance`) and only uses pods whose readiness
probe passes. Type `ClusterIP` means it is reachable only inside the cluster; from the laptop we
use `kubectl port-forward`, which opens a tunnel from `localhost:8080` to the Service.

### ConfigMap and Secret

- **ConfigMap**: settings that are not secret (provider, model name, rate limit). They live in
  `values.yaml`, so they are in git and reviewed like code.
- **Secret**: the Gemini key (and optionally the Langfuse keys). It is created by hand with
  `kubectl create secret`, so the key is never in a file, in git or in Helm's history.
  Be aware: a Kubernetes Secret is only base64-encoded, not encrypted. Anyone allowed to read
  Secrets in the cluster can read the key. In production you would add encryption at rest and a
  tool such as External Secrets (reads from a cloud secret manager) or Sealed Secrets.

### Security settings

The container runs as user 1000 (`app` in the Dockerfile), never as root, cannot gain more
rights (`allowPrivilegeEscalation: false`) and drops all Linux capabilities. If someone found a
hole in the app, they would land in a container with almost no rights.

### Autoscaler (`hpa.yaml`, off by default)

A HorizontalPodAutoscaler adds pods when their average CPU passes 80% of the request, and
removes them when it falls. It needs `metrics-server` in the cluster, which kind does not have.
It is off because each extra pod needs another ~3.5 GB of RAM, more than a laptop has spare, and
because StudyBot answers one request at a time per pod: scaling would only help with several
users at once.

## Run it on your laptop

Needs Docker Desktop (Settings > Resources: at least 8 GB memory; with less, a second pod or a
rolling update cannot be placed) and the three tools:

```bash
brew install kind kubectl helm
```

```bash
kind create cluster --name studybot          # 1. a one-node cluster (about 1 minute)
kubectl get nodes                            #    one node, STATUS Ready

make chunks                                  # 2. data/processed/chunks.jsonl must exist
docker build -t studybot:local .             #    the image (15-25 minutes the first time)
kind load docker-image studybot:local --name studybot   # copy it into the cluster

make k8s-secret                              # 3. the Gemini key from .env -> Secret studybot-keys

helm lint deploy/helm/studybot               # 4. check the chart
helm install studybot deploy/helm/studybot --wait --timeout 10m
kubectl get pods                             #    1/1 Running

kubectl port-forward svc/studybot 8080:80    # 5. leave running; open http://localhost:8080
PYTHONPATH=src python -m studybot.smoke      #    in a second window: five questions

kind delete cluster --name studybot          # 6. remove everything
```

`make` shortcuts: `k8s-cluster`, `k8s-image`, `k8s-secret`, `k8s-install`, `k8s-smoke`,
`k8s-down`.

Useful commands while learning:

```bash
kubectl get pods -w                          # watch pods change state (Ctrl+C to stop)
kubectl describe pod <name>                  # events: probes, OOMKilled, image problems
kubectl logs <name>                          # the app's output
kubectl delete pod <name>                    # and watch a new one appear
helm get values studybot --all              # the settings the release uses
helm upgrade studybot deploy/helm/studybot --set replicaCount=2   # a second pod
helm rollback studybot 1                     # back to the first version
```

## The CI job

`.github/workflows/k8s.yml` runs on pull requests and pushes that change the image or the chart
(and by hand under Actions > kubernetes > Run workflow):

1. checks that the repository secret `STUDYBOT_LLM_API_KEY` exists;
2. `helm lint --strict` and `helm template` (catches template errors in seconds);
3. downloads the three official PDFs and builds `chunks.jsonl` (it is not in git);
4. builds the image, starts a kind cluster inside the runner and loads the image into it;
5. creates the Secret, `helm install --wait` (fails if the pod is not ready within 10 minutes);
6. `python -m studybot.smoke` through a port-forward to the Service: four answerable questions
   (German and English) must be answered with a citation, one unanswerable question refused;
7. deletes the pod and checks that a new, ready pod with a different name replaces it;
8. on failure, prints pods, events and logs so the reason is in the job log.

## Questions an interviewer may ask

**Deployment vs pod?** A pod is one running instance; if it dies it is gone. A Deployment keeps a
number of pods running and replaces them, and rolls out new versions without downtime.

**Liveness vs readiness?** Readiness decides whether a pod gets traffic; liveness decides whether
it is restarted. A pod busy loading models is not ready, but it is not broken either.

**What happens when a pod uses too much memory?** It is OOMKilled and restarted;
`kubectl describe pod` shows `Last State: Terminated, Reason: OOMKilled`.

**How does the Service find the pods?** By labels (the selector), not by names or IPs.

**Why `IfNotPresent` and not `latest`?** With the tag `latest` Kubernetes always tries to pull
from a registry; the image only exists inside kind, so that pull would fail (`ErrImagePull`).

**Why Helm and not plain YAML?** One chart, different settings per environment (`--set` or a
values file per environment), and every install is a numbered release you can upgrade, inspect
and roll back.

**Is a Secret safe?** Base64, not encryption; protect it with access rules (RBAC), encryption at
rest and an external secret store.

## Limits of this setup

- kind is one node on one machine: there is no real failover if the machine goes down. It shows
  the mechanics, not production availability.
- The image is not in a registry; it is loaded into the cluster by hand (`kind load`). A real
  cluster would pull it from a registry such as Artifact Registry or GitHub Container Registry.
- No Ingress (public address, TLS): access is through port-forward only.
- One pod needs about 3.5 GB of RAM; two pods are the most a 16 GB laptop can hold next to
  everything else.
