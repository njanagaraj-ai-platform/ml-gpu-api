# model-service

Serves the newest `fashion-mnist` model from MLflow over HTTP, with [FastAPI](https://fastapi.tiangolo.com/). The
[training](https://github.com/njanagaraj-ai-platform/training) repo trains the model and registers each run as a new
version. Only programs with a Keycloak token can ask for a prediction.

## Run it

You need the VM from the [infra](https://github.com/njanagaraj-ai-platform/infra) repo with MLflow running, and at
least one training run. The VM shares no folders with your Mac, so clone this repo inside it:

```sh
limactl shell platform
git clone https://github.com/njanagaraj-ai-platform/model-service.git
cd model-service
sudo docker compose up --detach --build
```

The service loads the newest model version when it starts. To load a version you trained later, run
`sudo docker compose restart`. If MLflow is down or has no model yet, the service tries again every 5 seconds, and
answers 503 until it has one.

## Call it

nginx serves the API at https://api.localhost:8443. A program first gets a token from Keycloak with the
`model-api-client` client and its secret, then sends the token with each request. `scripts/get-token.sh` gets one. The
secret is in the infra repo's vault, so this assumes you cloned infra next to this repo. From this repo's folder on
your Mac:

```sh
TOKEN=$(cd ../infra && ansible-vault view inventory/group_vars/local/vault.yml \
  | awk -F'"' '/^vault_keycloak_model_api_client_secret:/ {printf "%s", $2}' \
  | ../model-service/scripts/get-token.sh)
curl --json @examples/ankle-boot.json --oauth2-bearer "$TOKEN" https://api.localhost:8443/predict
```

```json
{"label":9,"class":"Ankle boot","model_version":3}
```

A token lasts 5 minutes. After that, run the first command again.

| Endpoint | What it does |
|---|---|
| `POST /predict` | Takes `{"image": [...]}`: 28 rows of 28 grey values from 0 to 255, with the item light on a dark background, as in Fashion-MNIST. Returns the class and the model version that chose it. Needs a token. |
| `GET /health` | Says whether the model is loaded, and which version. Answers 503 until it is. |
| `GET /metrics` | Request counts by route and status, and response times, for Prometheus. Errors are the requests with a 5xx status. |
| `GET /docs` | FastAPI's page to try the API in a browser. Paste a token under **Authorize**. |

`examples/ankle-boot.json` is the first image in the
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) test set.

## How it connects

The container joins the `platform` Docker network and has no ports of its own:

- MLflow, at `http://mlflow:5000`: the service asks for the newest version of `fashion-mnist`, then downloads and
  loads it.
- Keycloak, at `http://keycloak:8080`: the service fetches the `platform` realm's public keys and checks each
  token's signature against them. It also checks that the token hasn't expired, that the realm at
  `https://auth.localhost:8443/realms/platform` issued it, and that its audience is `model-api`. A request without
  such a token gets 401. If the service can't reach Keycloak for the keys, it answers 503. `TOKEN_ISSUER` and
  `TOKEN_JWKS_URL` change the two addresses.
- nginx in the infra repo passes requests for https://api.localhost:8443 to `model-service:8000`. It doesn't
  serve `/metrics`.
- Prometheus will read `/metrics` at `model-service:8000` inside Docker, once the infra repo runs it.

MLflow saves the model with `torch.export`, and a newer PyTorch may not load it. Keep `torch` on the same version
here and in the training repo.

## Working on it

Install [uv](https://docs.astral.sh/uv/) and [pre-commit](https://pre-commit.com/), then:

```sh
pre-commit install
uv run pytest
```

The tests use fake models and an MLflow folder in place of the server, so they need no VM. CI runs them,
pre-commit, a gitleaks scan of the whole history, and a check that the image builds and starts.

To change a dependency, edit `pyproject.toml` and run `uv lock`. uv skips releases less than a week old, as
Dependabot does, and takes PyTorch from its CPU-only index.
