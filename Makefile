.PHONY: up up-offline smoke down

export SMOKE_WAV ?= data/audio/train_cut/engine1_good/pure_0.wav

up:
	docker compose up -d --build --wait

up-offline:
	uv run --no-sync python scripts/start_ollama.py
	docker compose up -d --no-build --pull never --wait

smoke:
	bash scripts/smoke.sh

down:
	uv run --no-sync python scripts/stop_services.py
