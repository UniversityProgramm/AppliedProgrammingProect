.PHONY: up smoke down

export SMOKE_WAV ?= data/audio/train_cut/engine1_good/pure_0.wav

up:
	docker compose up -d --build --wait

smoke:
	bash scripts/smoke.sh

down:
	uv run --no-sync python scripts/stop_services.py
