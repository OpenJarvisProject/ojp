# ojpd: the assistant daemon

`ojpd` runs the assistant in the background; clients only send what you say and show what comes
back. `ojpc` is the terminal client. The desktop and phone apps can become clients later (the
protocol below is meant as the first version of OJP-2, the client-daemon API).

Unlike the app's built-in engine (a small router, then at most a few grammar-forced tool calls),
ojpd gives a larger model the whole conversation and the tool list on every step and lets it decide:
answer, or call tools and look at the results, up to `[brain] max_steps` rounds. Tools that change
something that matters still ask you first, exactly as in the app.

## The brain

The model runs in llama.cpp's `llama-server` (any build: Vulkan, CUDA, ROCm, Metal, CPU). ojpd starts
it when a request needs it and stops it after `idle_unload_minutes` with nothing to do, so the model
only holds the graphics card while it is in use; it also dies with ojpd.

Which model it starts depends on the graphics memory free at that moment: the first `[[brain.tiers]]`
entry whose `min_free_vram_mb` fits, else the last entry. So a computer that is also used for games
can run a bigger model when the card is free and a smaller one while a game holds part of it.
Free memory is read from sysfs (AMD, Intel) or `nvidia-smi`; when it can't be read, only tiers with
`min_free_vram_mb = 0` count as fitting.

```toml
[brain]
server = "/path/to/llama-server"     # or just "llama-server" if it is on PATH
port = 18080                         # a free local port (8080 is often taken, e.g. by Steam)
idle_unload_minutes = 10

[[brain.tiers]]                      # the card is mostly free
name = "8B"
model = "/models/Qwen3-8B-IQ4_XS.gguf"
min_free_vram_mb = 5200
context = 8192

[[brain.tiers]]                      # a light game is running
name = "4B"
model = "/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
min_free_vram_mb = 3300
context = 8192

[[brain.tiers]]                      # the card is busy: small model on the processor
name = "CPU"
model = "/models/small.gguf"
gpu_layers = 0
context = 4096
threads = 4
```

Models need a chat template with tool calls (llama-server runs with `--jinja`); Qwen3 and
Qwen3-Instruct-2507 work well. Tiers from one model family share the tool-call format and behave
alike. With `url = "http://host:port"` ojpd uses a server you run yourself and starts nothing.

Measured on an RX 580 (8 GB, about 4.6 GB free with a desktop running), Vulkan, flash attention and
an 8-bit KV cache (ojpd adds these for GPU tiers):

| Model | Generation | 9-case tool test | Load |
|---|---|---|---|
| Qwen3-8B IQ4_XS | 31 tok/s (16 at 4K context) | 9/9 | 3-16 s |
| Qwen3-4B-Instruct-2507 Q4_K_M | 51 tok/s (42 at 4K) | 9/9 | 3-10 s |

The first request after loading reads the system prompt and tool list (about 2,500 tokens; a few
seconds on a GPU, minutes on an old CPU). After that the server keeps it cached and replies take a
few seconds.

## Running it

```bash
cargo build --release -p ojp-core --bin ojpd --bin ojpc
./target/release/ojpd &              # or as a systemd user service, below
ojpc                                 # talk; /new, /status, /unload, /quit
ojpc what is on my todo list         # one question
ojpc --status                        # what is loaded, free graphics memory
ojpc --unload                        # free the card now (e.g. before a game)
```

Ctrl-C stops a reply; a second one quits. `~/.config/systemd/user/ojpd.service`:

```ini
[Unit]
Description=OpenJarvisProject assistant daemon

[Service]
ExecStart=%h/.local/bin/ojpd
Restart=on-failure

[Install]
WantedBy=default.target
```

The model server's own output goes to `~/.local/share/ojp/llama-server.log`.

## Protocol

A Unix socket at `$XDG_RUNTIME_DIR/ojp/ojpd.sock` (or `$OJPD_SOCKET`), in a directory only your user
can open. One JSON object per line each way, with a `type` field.

Client to daemon:

| type | fields | meaning |
|---|---|---|
| `say` | `text` | something the user said |
| `approve` | `yes` | the answer to the last `ask` |
| `stop` | | stop the current reply now |
| `new` | | start a new conversation (answered with `done`) |
| `status` | | answered with `status` |
| `unload` | | free the graphics card (answered with `done`) |

Daemon to client:

| type | fields | meaning |
|---|---|---|
| `hello` | `name`, `version` | first line on every connection |
| `text` | `text` | reply text as it is written |
| `notice` | `text` | a grey line: model loading, limits reached |
| `tool` | `call` | a tool is running, e.g. `set_timer(minutes=5)` |
| `tool_result` | `text`, `ok` | what it returned (shortened) |
| `ask` | `question` | wants a yes or no: answer with `approve` |
| `done` | `text` | the request is finished; `text` is the whole answer |
| `error` | `text` | the request failed |
| `status` | `brain`, `free_vram_mb` | |

Each connection is its own conversation; the brain is shared, so a second client's request waits
for the first one's (it gets a `notice` saying so). Anything other than `approve` sent while an `ask`
is waiting counts as no. Closing the connection stops whatever it asked for.

```
> {"type":"say","text":"set a 5 minute timer"}
< {"type":"tool","call":"set_timer(minutes=5)"}
< {"type":"tool_result","text":"Timer set for 5 minutes.","ok":true}
< {"type":"text","text":"Done"}
< {"type":"text","text":", a 5-minute timer is set."}
< {"type":"done","text":"Done, a 5-minute timer is set."}
```

## Not done yet

- Reaching ojpd from other devices (the Noise-encrypted device link in `link/` is the plan), and the
  desktop and phone apps as clients.
- Game mode: unload or switch tiers when a game starts, not only when the next request loads a model.
- Idle tasks that propose instead of act, with an approval inbox.
- Speech in and out through the daemon.
