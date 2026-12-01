# Server Usage

`inferna.llama.server.launcher` starts and manages the upstream llama.cpp `llama-server` binary as a child process. The server exposes llama.cpp's OpenAI-compatible HTTP API.

Wheels do not ship `llama-server`. Build it with `make llama-server`, put one on `PATH`, or pass `server_binary=`.

The launcher's readiness check and `LlamaServerClient` use `requests` (`pip install requests`). Without `requests`, `wait_for_ready()` waits 2 s and returns `is_running()`.

`start()` raises `FileNotFoundError` when the model file is missing. It raises `RuntimeError` when the server is not ready within `timeout`, after stopping it.

`ServerConfig.webui` controls `llama-server`'s built-in web UI.

## Start a server

```python
from inferna.llama.server import ServerConfig, LlamaServer

config = ServerConfig(
    model_path="models/Llama-3.2-1B-Instruct-Q8_0.gguf",
    host="127.0.0.1",
    port=8080,
    ctx_size=4096,
    n_gpu_layers=-1,
)

with LlamaServer(config) as server:
    print(server.get_status())
    # Server is running at http://127.0.0.1:8080
```

`LlamaServer.start()` waits for `/health` to return 200 by default (`wait_for_ready=True`, `timeout=30.0`). Other methods:

| Method | Description |
|---|---|
| `start(wait_for_ready=True, timeout=30.0)` | Start the child process |
| `stop(timeout=10.0)` | Stop the child process |
| `restart(timeout=30.0)` | Stop, then start |
| `is_running()` | True while the child process is alive |
| `wait_for_ready(timeout=30.0)` | Poll `/health` until it returns 200 |
| `get_status()` | PID, config, and `/v1/models` response |
| `get_logs(lines=50)` | Recent stdout and stderr lines |

`start_server(model_path, **kwargs)` builds a `ServerConfig`, starts the server, and returns the `LlamaServer`:

```python
from inferna.llama.server import start_server

server = start_server("models/Llama-3.2-1B-Instruct-Q8_0.gguf", port=8080)
server.stop()
```

## Client

```python
from inferna.llama.server import LlamaServerClient

client = LlamaServerClient("http://127.0.0.1:8080")
print(client.health())
print(client.models())

response = client.chat_completion(
    [{"role": "user", "content": "What is 2+2?"}],
    max_tokens=100,
)
print(response["choices"][0]["message"]["content"])
```

`client.embedding(text)` calls `/v1/embeddings`. Start the server with `ServerConfig(embedding=True)` and an embedding model.

## Authentication

Set `api_key` or `api_key_file` on `ServerConfig`. The launcher passes `api_key` to `llama-server` in the `LLAMA_API_KEY` environment variable, not on the command line, so other users cannot read it from the process list. `api_key_file` is passed as `--api-key-file`.

Clients send the key as `Authorization: Bearer <key>`:

```python
config = ServerConfig(model_path="models/model.gguf", host="0.0.0.0", api_key="secret")
client = LlamaServerClient("http://127.0.0.1:8080", api_key="secret")
```

## ServerConfig reference

| Field | Default | `llama-server` flag |
|---|---|---|
| `model_path` | (required) | `-m` |
| `host` | `"127.0.0.1"` | `--host` |
| `port` | `8080` | `--port` |
| `api_prefix` | `""` | `--api-prefix` |
| `ctx_size` | `4096` | `-c` |
| `batch_size` | `2048` | `-b` |
| `threads` | `-1` | `-t` |
| `threads_batch` | `None` | `-tb` |
| `threads_http` | `-1` | `--threads-http` |
| `n_gpu_layers` | `-1` | `-ngl` (omitted when negative) |
| `main_gpu` | `0` | `--main-gpu` |
| `tensor_split` | `None` | `--tensor-split` |
| `embedding` | `False` | `--embedding` |
| `reranking` | `False` | `--reranking` |
| `metrics` | `False` | `--metrics` |
| `webui` | `True` | `--no-webui` when `False` |
| `slots` | `True` | `--no-slots` when `False` |
| `api_key` | `None` | `LLAMA_API_KEY` environment variable |
| `api_key_file` | `None` | `--api-key-file` |
| `ssl_key_file` | `None` | `--ssl-key-file` |
| `ssl_cert_file` | `None` | `--ssl-cert-file` |
| `timeout` | `600` | `--timeout` |
| `cache_reuse` | `0` | `--cache-reuse` |
| `extra_args` | `[]` | appended verbatim |

## API endpoints

The endpoints are `llama-server`'s. See the [llama.cpp server README](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) for the full list.

```bash
curl http://127.0.0.1:8080/health

curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is 2+2?"}], "max_tokens": 100}'
```
