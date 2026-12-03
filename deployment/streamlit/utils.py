import os

import requests


def _headers():
    """The API rejects requests without a matching x-api-key once it has
    API_KEY configured, so the demo reads the same variable from its own
    environment. No key configured means no header -- which is what the API
    does locally as well."""
    api_key = os.getenv("API_KEY", "").strip()
    return {"x-api-key": api_key} if api_key else {}


def predict_transaction(transaction_id, api_url=None):
    api_url = api_url or os.getenv("API_URL", "http://localhost:8000/predict")
    response = requests.post(
        api_url,
        json={"transaction_id": int(transaction_id)},
        headers=_headers(),
        timeout=60,
    )
    if response.status_code == 401:
        raise RuntimeError(
            "The API rejected this request: set API_KEY for this demo to the "
            "same value the API is running with."
        )
    if response.status_code == 429:
        raise RuntimeError("Rate limited by the API: wait a minute and retry.")
    response.raise_for_status()
    return response.json()
