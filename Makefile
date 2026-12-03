project_root=$(dir $(abspath $(lastword $(MAKEFILE_LIST))))

help:
	@echo "install           install package (poetry in venv)"
	@echo "shell             activate poetry env"
	@echo "lock              poetry lock"
	@echo "fmt               reformat code (black)"
	@echo ""
	@echo "build             run OpenShift build"
	@echo "build_local       run OpenShift build from local content"
	@echo ""
	@echo "docker_build      builds docker image"
	@echo "docker_run        run container with .env"
	@echo "docker_stop       stops docker container"
	@echo "docker_exec       shell into running container"

.PHONY: build help

build:
	oc -n platform start-build chatbot-llm --follow

build_local:
	oc -n platform start-build chatbot-llm --from-dir=. --follow

lock:
	poetry lock

install:
	python3.12 -m venv .venv && source .venv/bin/activate && poetry install

shell:
	poetry shell

fmt:
	black .

docker_build:
	docker build \
	--network host \
	-f ./Dockerfile -t chatbot-llm .

docker_run: docker_stop
	docker run -it --rm \
		--network bridge \
		-p 8501:8501 \
		-v ${project_root}:/usr/src/app \
		--env-file .env \
		--name chatbot-llm \
		chatbot-llm

docker_stop:
	- docker stop chatbot-llm

docker_exec:
	docker exec -it chatbot-llm bash
