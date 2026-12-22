.PHONY: test eval backend frontend docker-up lint

test:
	cd backend && python3 -m unittest discover -s tests -v

eval:
	cd backend && PYTHONPATH=. python3 -m eval.run_eval --variant treatment

backend:
	cd backend && uvicorn app.main:app --reload --port 8000

frontend:
	cd frontend && npm install && npm run dev

docker-up:
	docker compose up --build

lint:
	cd backend && python3 -m compileall -q app eval tests
