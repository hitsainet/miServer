---
sidebar_position: 5
title: "Codex with Your Own Model"
description: "Connect Codex to the model miServer has loaded: the catalog file, settings, tools, working offline, and what each error means"
---

# Tutorial: Codex with Your Own Model

Codex, in its command-line version, can use the model loaded in miServer. It connects to `/v1/responses`, and every answer
goes through whatever steering and probes are active on the server, as chat does.

Tested with Codex 0.180.0.

## Step 1: load a model that can call tools

Codex works by calling tools: it reads files, changes them and runs commands, all through a shell. The model's chat
template must support tool calls, and the model must be good at them.

- Choose an instruction-tuned model made for coding and tool use.
- Load it with a context window of 64,000 tokens or more. For a GGUF model (the llama.cpp file format), set the model's
  ceiling as described in [Model Management](/features/model-management#context-window).
- A GGUF model is the better choice for long sessions: it keeps the part of the prompt it has already read, so each step
  reads only what is new. Some models with a hybrid design, such as Qwen3.6, can do this only when the new prompt continues the
  old one exactly. At other steps they read the whole prompt again.

Note the model's name and its context length. Both are on the Models page.

## Step 2: install the catalog file

Codex knows nothing about your model. Without this file it assumes a window of 272,000 tokens, so it goes on long after your
model is full. The file also shortens what Codex sends with every request.

1. Download <a href="/codex-model-catalog.json" download>codex-model-catalog.json</a> and save it in the `.codex` folder of
   your home folder.
2. Replace `REPLACE-WITH-LOADED-MODEL-NAME` with the loaded model's name, exactly as miServer shows it.
3. Replace the `0` after `context_window` with the model's context length, for example `65536`.

Change both again whenever you load another model. Two signs tell you that a value is still wrong:

| What you see | Cause |
|---|---|
| `Model metadata for ... not found. Defaulting to fallback metadata` | The name in the file is not the name in your settings. Codex ignores the file |
| `context compacted` before every answer | `context_window` is still `0`, or far too small. Codex accepts a `0`, and then summarises the conversation every time |

## Step 3: point Codex at miServer

Add this to `config.toml` in the same folder, with your server's address, the model's name and the full path of the catalog
file. The first four lines must stand above every line that starts with `[`.

```toml
model = "your-loaded-model"
model_provider = "miserver"
model_catalog_json = "/home/you/.codex/codex-model-catalog.json"
web_search = "disabled"

[model_providers.miserver]
name = "miServer"
base_url = "http://localhost:8000/v1"
wire_api = "responses"
```

| Setting | Why |
|---|---|
| `model` | The loaded model's name, the same as in the catalog file |
| `model_catalog_json` | The file from step 2 |
| `web_search` | Web search runs on the vendor's service. Without this line Codex offers it, and miServer leaves it out |
| `base_url` | miServer's address, with `/v1` at the end |
| `wire_api` | The only kind of connection Codex supports |

No key is needed: miServer has no login.

## Step 4: check the connection

```bash
curl http://localhost:8000/v1/responses \
  -H "content-type: application/json" \
  -d '{"model": "your-loaded-model", "max_output_tokens": 500, "input": "Say hello"}'
```

Then start `codex` in a project and ask for something small. The **Coding agents** card on the Monitoring page counts the
request.

## Working without an outside network

Codex calls a few outside addresses by itself, for usage reports and plugins. It works without them. To stop it from trying,
add these lines to `config.toml`:

```toml
[analytics]
enabled = false

[features]
plugins = false
```

## What does not work

- **Web search** runs on the vendor's service, so it is not available here.
- **A forced output schema** (`codex exec --output-schema`) is refused. Codex always asks for a streamed answer, and miServer
  cannot hold a streamed answer to a schema.
- **Remote compaction**, where the vendor's service shortens a long conversation, is not available. Codex uses your model to
  write the summary instead.
- **Images and PDF files** (Portable Document Format) cannot be read.
  - The catalog file tells Codex that the model reads text only. Codex then replaces a picture with a short note before it
    sends anything, both in your message and when the model opens one. Keep `input_modalities` as it is.
  - Without the catalog file, Codex sends the picture. A picture or a PDF that a tool returns becomes a note, and the session
    goes on. One in your own message is refused. It stays in the conversation, so every later message is refused too: start
    again with `/new`.
  - To work with a PDF, ask Codex to turn it into text first, for example with `pdftotext`.

## What is different from the hosted service

- **Files are changed through the shell.** Codex's separate patch tool is not offered.
- **Reasoning** is not shown by default. To see it, add `show_raw_agent_reasoning = true` above the first `[` line of
  `config.toml`. The model reasons either way, and that takes time and output tokens.
- **Effort** (`model_reasoning_effort`) changes something only if the model's chat template reads it.
- **Nothing is stored on the server.** Codex keeps the conversation on your computer and sends all of it every time.
- **One request at a time** is the usual setting, so several sessions or subagents wait for each other. They also make the
  engine forget the prompt it was holding.

Whatever miServer could not use is named in the `X-miLLM-Ignored-Fields` response header. Codex always sends a few such
fields, so an entry there is not a fault.

## When something fails

Codex tries some errors again by itself and shows `Reconnecting...` while it does. The message comes after the last try.

| Message | What to do |
|---|---|
| `The model '...' is not loaded` | Use the name the message gives, in `config.toml` and in the catalog file |
| `No model is loaded` | Load a model, then send the request again. The same is said while a model is still loading |
| `Codex ran out of room in the model's context window` | Send another message, for example "go on". Codex shortens the conversation first, then continues. If it happens often, check `context_window` in the catalog file. If it happens at once, load the model with a larger window |
| `Incomplete response returned, reason: max_output_tokens` | The answer reached the end of the window and was cut. Send another message to go on |
| `Please try again in ...s`, or `queue is full` | The server is busy. Codex waits and tries again by itself. If it gives up, send the message again |
| `The request has tools, and ...` | The model's template does not support tool calls. Load another model |
| `... is an image, and the loaded model ...`, or the same with `a PDF` | Your own message holds a file the model cannot read. Start again with `/new`, and install the catalog file |
| `bwrap: ...` in the result of every command | Not from miServer. Your computer does not allow the sandbox in which Codex runs commands. See Codex's own documentation |

Each code is explained in [Coding-agent errors](/reference/error-codes#coding-agent-errors).
