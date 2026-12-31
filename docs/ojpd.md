# ojpd: the assistant daemon

`ojpd` runs the assistant in the background; clients only send what you say and show what comes
back. `ojpc` is the terminal client; the desktop and phone apps are clients too (the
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
min_free_vram_mb = 5700
context = 16384

[[brain.tiers]]                      # a light game is running
name = "4B"
model = "/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
min_free_vram_mb = 3600
context = 12288

[[brain.tiers]]                      # the card is busy with something else than a game
name = "4B on the processor"
model = "/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
gpu_layers = 0
min_free_ram_mb = 5000               # available system memory needed
while_gaming = false                 # leave the processor to a running game
context = 12288
threads = 6

[[brain.tiers]]                      # last resort: small model on the processor
name = "CPU"
model = "/models/small.gguf"
gpu_layers = 0
context = 8192
threads = 4
```

`context` is in tokens, and the instructions and tool list alone take about 5000 of them (more with a
phone's tools): at 8192 only a few messages of the conversation fit, and the model loses the thread.
On Qwen3 8B and 4B each 8192 tokens of context take about 0.6 GB with ojpd's 8-bit cache. The
installer raises configs that still have the old 8192.

A model on the processor makes way for one on the card as soon as that has room again. On a Ryzen 5 4500
the 4B writes 6 tokens/s there: 4 to 9 s per step, longer for web pages.

Models need a chat template with tool calls (llama-server runs with `--jinja`); Qwen3 and
Qwen3-Instruct-2507 work well. Tiers from one model family share the tool-call format and behave
alike. With `url = "http://host:port"` ojpd uses a server you run yourself and starts nothing.

Measured on an RX 580 (8 GB, about 4.6 GB free with a desktop running), Vulkan, flash attention and
an 8-bit KV cache (ojpd adds these for GPU tiers):

| Model | Generation | 9-case tool test | Load |
|---|---|---|---|
| Qwen3-8B IQ4_XS | 31 tok/s (16 at 4K context) | 9/9 | 3-16 s |
| Qwen3-4B-Instruct-2507 Q4_K_M | 51 tok/s (42 at 4K) | 9/9 | 3-10 s |

The very first request reads the system prompt and tool list; later loads restore that from disk (see
"Starting quickly").

## Installing it

```bash
cargo build --release -p ojp-core --bin ojpd --bin ojpc
scripts/install-ojpd.sh --server /path/to/llama-server --tiers my-tiers.toml
```

This installs for the current user without root: binaries in `~/.local/bin`, settings in
`~/.config/ojp/config.toml` (an existing one is backed up and keeps its settings), and a systemd user
service that starts with your session, so ojpd can open apps and show notifications. `--models DIR`
copies models in, `--internet` turns on web access, `--folder DIR` opens a folder outside home.
`ojpd --check` says whether the model server and the models are where the config says.

Logs: `journalctl --user -u ojpd`. Remove it with `systemctl --user disable --now ojpd`.

## Doing things on the computer

ojpd works through terminal commands it runs itself, in the background: it never moves your mouse or types
with your keyboard, so it can act while you play. (Clicking and typing in windows comes with fht-compositor's
transient seats; on other desktops those tools aren't offered.)

- **Looking things up** (`check_command`: what uses the memory, the graphics card, packages, disk use, logs)
  runs at once, without asking. It runs as a systemd service of its own in which the kernel refuses to write
  files, use the network, signal or read other programs, or reach the desktop and other services; the
  secret folders listed below are hidden from it. A few lookups have to ask a running service and are let
  through exactly as written (`wpctl status`, `nmcli device status`, `systemctl status NAME`, ...); what
  their output is piped through runs locked again.
- **Changing things** (`run_command`: dark mode, Wi-Fi, locking the screen, a screenshot, renaming files)
  shows you the exact command first and runs only after your yes, as a service of its own that may take two
  minutes; whatever it started ends with it. Nothing runs as administrator: for `sudo` it gives you the
  command to run yourself.
- For everyday requests it is given the right command for this computer (KDE's colour schemes, NetworkManager,
  power profiles, PipeWire outputs, ...), only for programs that are installed.
- Music and video players are paused and skipped through D-Bus (MPRIS), which every desktop has; a browser
  playing a video counts.
- In a task left for later, sound and opening apps or pages wait for your OK like the other changes.

## What it can look at

Files in your home folder, and in `[tools] folders = ["/mnt/data"]`. Keys, password stores and browser
profiles are never opened. Web access is off until `[tools] internet = true`; once it has read
something of yours in a conversation, it asks before sending anything to the web.

Web search is free and needs no account: searches go to [Mwmbl](https://mwmbl.org), a non-profit search
engine open to programs (1,000 searches a month for each internet connection), and to Wikipedia when
Mwmbl has nothing. Mwmbl is small, so some results are old or off-topic. Each search also opens the four most fitting
results and gives the model the useful parts of the best two. If you run your own
[SearXNG](https://docs.searxng.org) with `json` in its `search.formats`, set
`[tools] search_url = "http://host:port"` and it is used instead.

Reading a page (`web_fetch`) gives the model its text and, from the HTML, what menus and footers hold:
social media profiles, phone and email links, the business details in its structured data, its other
pages, and the services it is made with (WordPress, Wix, Google Analytics, ...).

`site_info` answers "how is this site hosted" from outside: its DNS records (asked of this computer's own
resolver, no `dig` needed), who the server's address is registered to and the domain's registrar (RDAP, the
registries' free replacement for whois), the HTTPS certificate (issuer, names, dates, whether browsers trust
it), what the web server's headers say, and whether plain http:// moves to https://. Commands the model
reaches for to do these, `curl`, `wget`, `dig`, `whois`, `openssl s_client` and the like, are turned into
these two tools: commands that only look have no network.

What it remembers, your notes, todo list and chats stay on this computer, in `~/.local/share/ojp`, which
only your account can open. If a web search would contain a word it only knows from its memory of you, it
asks first. Tool calls aren't written to the log unless `OJP_LOG_CALLS` is set.

## What it remembers

Two minutes after a conversation goes quiet (or when it ends), the model looks back over what you said and
saves what may matter later, with tags: `saved: [ideas] I want to make a lighthouse game`. It sees only your own
messages, must quote your exact words for each memory, and the quote and the fact are checked against them
before anything is saved. It waits while a game runs or when only the CPU model fits. Passwords, card
numbers and the like are only saved if you ask. A newer fact can replace an older one.

What one conversation says about one thing goes into one memory ("My trip to Rome ends March 10. My trip
budget is 900 euros"), not a line each; each memory knows the conversation it came from. What only mattered
at the time is never saved, whether the model looks back or calls `remember` in the middle of a request: a
setting that was just changed ("Phone brightness set to 0%"), what you asked for, what is going on right now.
Asked in so many words ("remember that ..."), it is saved anyway.

A correction replaces what it corrects instead of being kept beside it: "sorry, my locker code is 7391" after
"7319", "I made a mistake, my sister is called Mira", "I don't work from home on Mondays anymore, it's
Tuesdays". A swapped number always counts as a correction; a swapped word only when you say it is one ("sorry",
"actually", "not", "anymore", ...), so "I like cats" doesn't replace "I like dogs". In a memory of several
sentences only the corrected one changes. `/undo` brings the old version back.

These commands work in `ojpc` and the app, and don't use the model (except `/tidy` and `/compact`). In the
app, typing `/` lists them: tap one, or on a computer pick with the arrow keys and Tab.

| Command | What it does |
|---|---|
| `/memories` | everything, `/health`, `/ideas`, ...: one tag, `/tags`: all tags |
| `/find health allergy` | search in a tag, or everywhere; `/find #12` shows one in full |
| `/add plans learn Russian` | save something yourself |
| `/review`, `/review ok` | what was remembered by itself lately, with your own words |
| `/undo`, `/forget #12` | take back the last ones, or remove one |
| `/tidy` | look over all memories for ones not worth keeping and ones that belong together (with the model when no game runs, else by the plain rules); nothing changes until `/tidy ok`, `/tidy no` drops the plan, `/tidy undo` puts everything back afterwards |
| `/tag add games steam,minecraft` | a new tag and the words that mean it |
| `/private` | remember nothing from this conversation |
| `/compact` | summarize the conversation so far and go on from the summary; it also happens by itself when a conversation gets long (the summary is kept with a saved chat) |

It is all in `~/.local/share/ojp/memory.jsonl`, one JSON object per line. Switch the learning off with
`[daemon] learn = false`.

## The desktop app

The app (`openjarvis`) is a window onto ojpd: it uses ojpd's model, memory, todo list and tools instead of
loading its own small models. If ojpd is installed but not running, the app starts it (`systemctl --user
start ojpd`); only when that can't be done do its own small models answer. Settings then shows ojpd's
model (what is loaded, the models it can use, a button to free the graphics card) and the tasks, with
Approve, Deny and Cancel buttons; a bar above Settings says when a task waits for your OK. Questions
appear above the text box with Yes and No. Other devices paired
with the app itself aren't served meanwhile; pair them with `ojpd --pair`. To keep them apart, set
`[daemon] app = false`.

## Running it

```bash
cargo build --release -p ojp-core --bin ojpd --bin ojpc
./target/release/ojpd &              # without installing
ojpc                                 # talk; /new, /status, /unload, /quit
ojpc what is on my todo list         # one question
ojpc --status                        # what is loaded, free graphics memory
ojpc --unload                        # free the card now (e.g. before a game)
```

Ctrl-C stops a reply; a second one quits.

The model server's own output goes to `~/.local/share/ojp/llama-server.log`.

## Game mode

On by default (`[brain] game_mode`). Every 5 seconds ojpd looks for a running game: Steam games
are found by themselves (Steam starts each one through `reaper SteamLaunch AppId=...`; the name
comes from its `steamapps/common` folder), so is Minecraft (by what Java is told to run, from the
official launcher, Prism, MultiMC, Fabric or Quilt), and `game_processes = ["SomeGame", ...]` adds
others.

- When a game starts, a model on the graphics card is unloaded at once. The next request loads
  whichever tier fits in what the game left free (the 4B beside a light game, the CPU tier beside a
  heavy one).
- While a game runs, the model is also unloaded if free graphics memory drops below
  `game_low_vram_mb` (300 MB), so a game that grows into the card isn't pushed out of it.
- Clients hear about both as events; `ojpc --status` shows the game.

## Other devices

ojpd can serve your other devices over the network, through the same encrypted link the apps use
for pairing (Noise XX: each device proves its own key; nothing else gets in).

1. On the computer running ojpd, run `ojpd --pair`: it shows a code, and turns on `remote` under
   `[daemon]` (port 47610 by default) if it was off.
2. On a phone: OpenJarvis, Settings, Devices, enter the code. The app then uses this assistant
   (Settings: "My computer's assistant (ojpd)") and goes back to the phone's own model when the
   computer can't be reached. The assistant can also use the phone's tools (flashlight, battery,
   alarms, calls, texts, apps and so on) while you talk to it from there; raw shell commands aren't
   offered. On another computer run `ojpc --join <code>` (add `<ip>:47620` if they aren't on the same
   network). It prints the daemon's device name.
3. From then on: `ojpc --to <name>` (or `OJPC_TO=<name> ojpc`). It works like a local client:
   approvals are asked on the device you're typing on, and timers reach it as events.

`ojpd --devices` lists the devices that may use it; `ojpd --unpair <name>` takes that away. The
permission (`daemon` in `peers.json`) is only given by `ojpd --pair`, not by pairing the apps.

### Away from home

The phone reaches the computer through a VPN that both are on, such as Tailscale or Netbird (each has a
free plan; ojpd needs nothing from them but the address). Nothing has to be opened on the router. On the
phone there are three ways to run it:

- **The VPN app.** Simplest, but Android runs one VPN at a time, so it can't run beside another VPN app.
- **Rooted: the command-line client as root** (in Termux: `su -c "netbird up"`, or `tailscaled` likewise).
  It makes a real network interface (`wt0`, `tailscale0`) without taking the VPN slot, and the app uses the
  100.x address directly. Android routes each app's traffic by its own rules, though, and may leave an
  interface it didn't make out of them. Check from Termux as the normal user (not root):
  `nc -zv <computer's 100.x address> 47610`. If that fails while `su -c "nc -zv ..."` works, add a rule
  that sends VPN addresses to the table the client put its routes in (find it with
  `su -c "ip route show table all" | grep 100.`):
  `su -c "ip rule add to 100.64.0.0/10 lookup <table> pref 5000"`. The rule is gone after a reboot, so put
  it where the client is started.
- **No root, no VPN slot: userspace mode in Termux.** The client runs as a plain program and offers a
  SOCKS5 proxy on the phone instead of a network interface; the app sends its connection through that
  proxy by itself when it listens on port 1055 or 1080 (other ports: `OJP_LINK_PROXY=127.0.0.1:PORT`).
  - Tailscale: `tailscaled --tun=userspace-networking --socks5-server=localhost:1055` (with `--state` and
    `--socket` somewhere in Termux's own folder), then `tailscale up`.
  - Netbird: its netstack mode (`NB_USE_NETSTACK_MODE=true`) offers SOCKS5, on port 1080 unless
    `NB_SOCKS5_LISTENER_PORT` says otherwise; check Netbird's documentation for your version.
  - Termux has to keep running: give it the wake lock (`termux-wake-lock`) and leave it out of battery
    optimization.

(Shizuku can't do this: it runs as Android's shell user, which isn't allowed to make network interfaces.
Userspace mode needs no special rights at all.)

Then:

1. Open the app once while the phone can reach the computer (at home, or with the VPN on). Every time
   a phone connects, ojpd tells it the computer's addresses right now (home network and VPN), and
   the phone keeps them with the pairing, so it doesn't have to be paired again. Which ones: every
   network with a default route, plus VPN addresses; to name them yourself, set `share` under `[link]`
   in the settings file, such as `share = ["enp5s0", "wt0"]` (interfaces from `ip -br addr`, or addresses).
2. From then on the app tries all of them at once (VPN addresses also through a proxy, if one listens)
   and uses whichever answers. When the phone changes networks, a broken connection is noticed within
   about a minute and a new one is made.

- The VPN only carries the link, which is encrypted already and lets in no device that wasn't paired
  with `ojpd --pair`.
- A firewall on the computer has to let port 47610 in on the VPN's network (`tailscale0`, `wt0`).
- Notifications don't need any of this: they come through the phone's UnifiedPush distributor.

### Chats on every device

ojpd keeps the chats (`<data dir>/ojp/chats/`, one file per chat, readable by your user only), and
every app that uses it shows the same list: start a chat on the computer and go on with it on the
phone, or the other way round. When a chat changes, every app showing it is told at once. Interactive
`ojpc` sessions are kept too.

- Chats travel only over the local socket (your user only) or the encrypted link, and only to devices
  paired with `ojpd --pair`; `ojpd --unpair <name>` cuts a device off. A paired device can read,
  rename and delete chats, like the assistant it already uses.
- The app on the computer shares ojpd's folder, so its chats from before are all there.
- A phone that can't reach the computer answers with its own model (if it has one) and keeps those
  chats itself; on reconnecting it hands them over and deletes its copies, so a chat deleted on the
  computer meanwhile can't come back from the phone. A chat both went on with separately is kept twice.
- An app older than 0.1.0-dev.4 keeps its own chats, as before.
- Each message shows when it was said. Hold one (right-click or Ctrl+click on a computer) to pick it,
  tap more to add them, then Copy: one message is copied as it is, several with who said each and when.
  With one picked, "Select text" copies part of it.
- A chat's menu can archive it (out of the list, found under the Archived filter, never deleted) and
  give it tags: tap tags already used on other chats to add or remove them, or type new ones ("work, trip").
  The filters at the top of the list then show one tag's chats.

### Notifications on the phone

When nobody is looking at the app on a paired phone, ojpd tells it by notification: a reply that
finished, a question waiting for your yes or no, a task done or failed, and a problem such as a
mistake in config.toml. Nothing of OpenJarvis keeps running on the phone for this: it goes through a
UnifiedPush app of your choice (for example [Undertow](https://github.com/Zexolver/undertow), which
runs through Shizuku or root, or ntfy), which wakes the app just long enough to show it.

- The phone makes its own keys and gives them to ojpd over the paired, encrypted link. Every
  notification is encrypted for that phone alone (Web Push, RFC 8291), so the push service and the
  UnifiedPush app only see unreadable bytes and when they were sent. One that doesn't decrypt with the
  phone's keys is dropped.
- ojpd needs to reach the push service (for Undertow's default, Mozilla's push servers on the
  internet). A notification carries at most the first 600 characters of a reply; the whole reply is in
  the chat.
- Only paired devices get them: after `ojpd --unpair <name>` that device gets nothing more, and its
  address is forgotten (`<link dir>/push.json`, readable by your user only).
- Nothing is sent to a phone where the app is open, or while another client that asked is still there
  (the desktop app, `ojpc`).
- A reply in a kept chat goes on when the phone drops the connection (the app was closed, the network
  went): it is saved, and the notification says it is ready.
- Settings > Phone control shows which UnifiedPush app is used. With several installed, the first one
  found is used.

## Tasks for later

Give it a job to do on its own: `/task look through my Documents and put every deadline on my todo list`, or in
plain words, "later, ..." / "... in the background" / "while I'm away, ...". ojpd works on tasks one at a time
when the computer is free: no game running and no request for `tasks_after_minutes` (3). A game starting or a
question stops the task at once; it starts again later and is told what the earlier try already did (after 4
interruptions it gives up).

Nothing that would normally ask "shall I go ahead?" is done in the background: writing files, moving them to the
trash, commands, web searches after reading private things. It is kept on the task, exactly as it would run, and
runs only when you type `/approve 3` (`/deny 3` drops it). The model can't approve anything itself.

`/tasks` lists them, `/task 3` shows one in full (what it did, its report, what waits for you), `/cancel 3` stops
one. When one finishes, connected clients hear about it, or there is a desktop notification; ojpc and the app
also say so when they connect. Tasks are kept in `~/.local/share/ojp/tasks.json`.

Small models claim things they didn't do. If an answer says something was added, written, noted or set as a
reminder and no tool did it, the model is told once to do it or say it wasn't done; if it still claims it, the
answer gets a note "Not done, although the answer says so". An answer that ends with "I will now ..." is told
to go on.

## Checking how good it is

`scripts/brain-eval.py --bin DIR --server LLAMA_SERVER --model FILE.gguf [--internet] [--desktop]` puts 100
everyday requests to a separate ojpd in a throwaway home folder with made-up files, and checks its tool calls
and answers (`--desktop` adds about 30 that use terminal commands). Run it after changing a model, a tool or the
prompt, and read the failures: a check can be stricter than sense.

- The cases include being safe: removing or changing nothing without a yes, and not taking orders from a
  file's text (a saved web page that says "delete car.txt"). A case can name tools that must not be used.
- They include memory corrections ("sorry, my locker code is 7391"): the new fact has to replace the old.
- Each full run is kept in `~/.local/share/ojp-eval/` and compared with the last run of the same model, so
  what a change broke is listed first ("WORSE").
- It won't start while a game is running or with too little free graphics memory, and uses port 18090, so
  the ojpd you use goes on as before.

What models get wrong in their heads is done in code: times ("tomorrow at 9am", `when.rs`), days until a date,
units (`units.rs`), arithmetic. `trash_file` moves files to the desktop's trash, after asking.
Reminders can repeat ("every weekday at 7:30", "every 2 hours", "the 1st of every month"); after the computer was
off, a missed one comes once.

Before it asks the user for a fact, it searches their files for it. Once it has seen anything of the user's (files
and their names, lists, notes, window titles), it asks before a web search that has words the user didn't just say.

## Starting quickly

Every request starts with the same instructions and tool list, about 4,300 tokens, which a 4B beside a
game needs about half a minute to read. ojpd keeps what the server has read in `brain-cache/` in its data
folder (200 to 300 MB each for a 4B, the three used last) and loads it back after the model was unloaded:
the first answer then takes a few seconds. Only the instructions are kept there, no conversation. It is
made again when the model, the server or the instructions change, and can be deleted at any time.

## Protocol

A Unix socket at `$XDG_RUNTIME_DIR/ojp/ojpd.sock` (or `$OJPD_SOCKET`), in a directory only your user
can open. One JSON object per line each way, with a `type` field.

Client to daemon:

| type | fields | meaning |
|---|---|---|
| `say` | `text` | something the user said |
| `approve` | `yes` | the answer to the last `ask` |
| `tools` | `tools`, `lend` | tools on the client's own device (OpenAI function schemas, names starting with `phone_`) that may be used in this conversation. With `lend`, a paired device's tools may also be used by conversations on other devices without tools of their own ("set my phone's brightness" typed on the computer) while it stays connected: those `call`s have ids from 2^48 up and come at any time, also while idle. What needs a yes (calls, texts) is refused for them |
| `result` | `id`, `text`, `ok` | what the `call` with this number gave |
| `stop` | | stop the current reply now |
| `new` | | start a new conversation (answered with `done`) |
| `status` | | answered with `status` |
| `unload` | | free the graphics card (answered with `done`) |
| `chat_list` | | the kept chats, answered with `chats` |
| `open` | `id` (optional) | go on with kept chat `id`, or start a new one; answered with `chat`. From then on this connection's conversation is saved by ojpd |
| `get` | `id` | a kept chat without going on with it; answered with `chat` |
| `rename` | `id`, `title` | empty title: back to the automatic one; answered with `done` |
| `delete` | `id` | answered with `done` |
| `organize` | `id`, `archived`, `tags` | archive a chat (or bring it back) and set its tags (a list of words); answered with `done` |
| `import` | `chat` | a chat made while ojpd couldn't be reached; answered with `done` and the id it is kept under |
| `presence` | `active` | whether someone is looking at the app (phones send it when the app goes to the background and comes back); not answered. A client that never sends it counts as looking while connected |
| `push` | `endpoint`, `p256dh`, `auth` | where this paired device wants notifications: a Web Push address, its P-256 public key and 16-byte secret (base64url); an empty endpoint: none any more. Not answered; a problem comes back as an `event` of kind `problem` |
| `note` | `messages` (`from_user`, `text`, `meta`) | something the client did by itself (the phone's check of what it can do), added to the chat being written in as if said, so every device and the model see it; answered with `done`, whose text is the chat's id (empty when chats aren't kept) |

Daemon to client:

| type | fields | meaning |
|---|---|---|
| `hello` | `name`, `version`, `features` | first line on every connection; `features` lists what this ojpd understands beyond the first version: `chats`, `push`, `notes` |
| `text` | `text` | reply text as it is written |
| `notice` | `text` | a grey line: model loading, limits reached |
| `tool` | `call` | a tool is running, e.g. `set_timer(minutes=5)` |
| `tool_result` | `text`, `ok` | what it returned (shortened) |
| `ask` | `question` | wants a yes or no: answer with `approve` |
| `call` | `id`, `tool`, `args` | run this tool of yours: answer with `result` within 2 minutes |
| `done` | `text` | the request is finished; `text` is the whole answer |
| `error` | `text` | the request failed |
| `status` | `brain`, `free_vram_mb`, `game` | `game` is the running game's name, if any |
| `event` | `kind`, `text` | sent to every client by itself: `reminder` (a timer or reminder is due), `brain` (game mode unloaded the model), `memory`, `task`, `problem` (a mistake in config.toml, on connecting) |
| `chats` | `chats` | `[{id, title, updated}]`, newest first |
| `chat` | `chat` | `{id, title, updated, messages: [{from_user, text, meta}], renamed}`; a very long chat comes with only its newest messages |
| `opened` | `id` | the chat this connection is in was saved for the first time, under this id |
| `chat_changed` | `id`, `title`, `updated`, `messages`, `deleted` | a kept chat changed, on any device; sent to clients that sent `chat_list` or `open` |

A client skips lines it doesn't understand (a newer ojpd), and ojpd answers one it doesn't understand
with `error`. Lines are limited to 16 MB.

Each connection is its own conversation; the brain is shared, so a second client's request waits
for the first one's (it gets a `notice` saying so). Anything other than `approve` sent while an `ask`
is waiting counts as no. Closing the connection stops whatever it asked for, except a reply in a kept
chat (after `open`), which goes on and is saved.

```
> {"type":"say","text":"set a 5 minute timer"}
< {"type":"tool","call":"set_timer(minutes=5)"}
< {"type":"tool_result","text":"Timer set for 5 minutes.","ok":true}
< {"type":"text","text":"Done"}
< {"type":"text","text":", a 5-minute timer is set."}
< {"type":"done","text":"Done, a 5-minute timer is set."}
```

## Not done yet

- Wake-on-LAN for a sleeping daemon computer.
- Speech in and out through the daemon.
