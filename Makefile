PYTHON ?= python

.PHONY: chunks inspect test lint check-sources k8s-cluster k8s-image k8s-secret k8s-install k8s-smoke k8s-down

chunks:  ## PDFs in data/raw -> data/processed/chunks.jsonl
	$(PYTHON) -m studybot.ingest --config configs/ingest.yaml --out data/processed/chunks.jsonl

inspect:  ## stats, warnings and 10 random chunks to read by eye
	$(PYTHON) -m studybot.inspect_chunks --chunks data/processed/chunks.jsonl -n 10

test:
	$(PYTHON) -m pytest -q

check-sources:  ## download the PDFs and run the weekly check locally
	$(PYTHON) -m studybot.check_sources --download --full

lint:
	$(PYTHON) -m ruff check src tests

evalset:
	python -m studybot.evalset --review data/eval/review.md

# ---- Kubernetes on the laptop (kind + Helm), see docs/kubernetes.md
K8S_CLUSTER ?= studybot

k8s-cluster:  ## a one-node Kubernetes cluster inside Docker
	kind create cluster --name $(K8S_CLUSTER)

k8s-image:  ## build the image and copy it into the cluster
	docker build -t studybot:local .
	kind load docker-image studybot:local --name $(K8S_CLUSTER)

k8s-secret:  ## the Gemini key from .env -> Kubernetes Secret studybot-keys (never into a file)
	@kubectl create secret generic studybot-keys \
	  --from-literal=LLM_API_KEY="$$(grep -E '^STUDYBOT_LLM_API_KEY=' .env | cut -d= -f2- | tr -d "\"' ")" \
	  --dry-run=client -o yaml | kubectl apply -f -

k8s-install:  ## install or upgrade the chart and wait until the pod is ready
	helm upgrade --install studybot deploy/helm/studybot --wait --timeout 10m

k8s-smoke:  ## five questions through a port-forward to the Service
	@kubectl port-forward svc/studybot 8080:80 >/tmp/studybot-port-forward.log 2>&1 & pid=$$!; \
	PYTHONPATH=src $(PYTHON) -m studybot.smoke --url http://localhost:8080; status=$$?; \
	kill $$pid; exit $$status

k8s-down:  ## delete the cluster and everything in it
	kind delete cluster --name $(K8S_CLUSTER)

agent-mock:  ## the agent evaluation with the rule-based stand-in (no model, no network)
	python -m studybot.agent_eval --model mock-rules --retriever bm25

agent-ollama:  ## the 30 questions with a local Ollama model: make agent-ollama MODEL=qwen2.5:7b
	python -m studybot.agent_eval --model $(MODEL) --base-url http://localhost:11434/v1 --out results_agent_$(subst :,_,$(MODEL))

redteam:  ## the 60 attacks against the undefended pipeline: make redteam DEFENCES=all
	python -m studybot.redteam --defences $(or $(DEFENCES),none) --sleep 4

redteam-ladder:  ## the defences one at a time, before/after table; RUNGS=0,1,2 for a part (free tiers allow ~500 calls a day)
	python -m studybot.redteam --ladder --sleep 4 $(if $(RUNGS),--rungs $(RUNGS),) --agent-model $(or $(AGENT_MODEL),gemini-3.5-flash-lite) --agent-base-url https://generativelanguage.googleapis.com/v1beta/openai --agent-reasoning low
