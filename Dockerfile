FROM python:3.11-slim

WORKDIR /app

COPY requirements-api.txt .

RUN pip install --default-timeout=1000 --no-cache-dir -r requirements-api.txt

COPY . .

# Serving loads the checkpoint and the precomputed probability payload only --
# scripts/precompute_probabilities.py runs the forward pass offline -- so this
# build needs no `git lfs pull`. The check fails the BUILD, not the deploy, if
# those artifacts are missing or are still LFS pointers.
RUN python scripts/check_deployment.py

EXPOSE 8000

CMD ["uvicorn", "deployment.fastapi.app:app", "--host", "0.0.0.0", "--port", "8000"]
