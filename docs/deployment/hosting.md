# Hosting Guide

## What's committed vs. what's a secret

- **Source code**: committed normally.
- **Model checkpoint and graph artifact** (`models/production/*.pt`,
  `data/graph/*.pt`): both committed, intentionally. The graph is
  LFS-tracked (`.gitattributes`); the checkpoint is small enough to stay
  a normal Git blob.
- **Secrets** (API keys, tokens): never committed. Use environment
  variables (`.env`, Render/Space environment settings) -- see
  `.env.example` for the full list this project uses.

## Render

Use the Dockerfile as the service image and expose port `8000`. Set
runtime environment variables from `.env.example`. The model checkpoint
and graph artifact arrive via the normal `git clone` + LFS pull as part
of the build -- see `docs/deployment/production-runbook.md` for how to
verify LFS actually resolved real content in that environment, and for
the known full-graph startup memory limitation on Render's free tier.

## Hugging Face Spaces

**Status: active**, not legacy. `deployment/huggingface/` is a real
Streamlit Space (`sdk: streamlit`, `app_file: app.py`) that runs
inference in-process -- not a static placeholder page. The `src/` code it
imports is not duplicated by hand: run
`scripts/package_huggingface_space.py` to assemble a self-contained
package from the authoritative `src/`, then push the result to the
Space's git repo. There is no CI workflow doing this automatically yet.
The model checkpoint and graph artifact are pushed directly to the
Space's own git repo via Git LFS (see
`deployment/huggingface/README.md`).

## Streamlit Community Cloud

The currently-recommended primary live demo link (see main `README.md`).
Deploys `deployment/streamlit/app.py` directly from this GitHub repo and
calls whatever `API_URL` it is given. Note that the Render-hosted API it
points at by default cannot run on Render's 512 MB free tier (see the
runbook); point `API_URL` at a host with at least 3 GB of RAM.

## Security

Do not commit `.env` files or raw financial data. The model checkpoint
and graph artifact ARE committed, deliberately -- the graph through Git
LFS, the checkpoint as a normal blob. See above.
