---
sidebar_position: 4
title: "Claude Code with Your Own Model"
description: "Connect Claude Code to the model miServer has loaded: settings, context window, tools, working offline, and what each error means"
---

# Tutorial: Claude Code with Your Own Model

Claude Code can use the model loaded in miServer. It connects to `/v1/messages`, and every answer goes through whatever
steering and probes are active on the server, as chat does.

Tested with Claude Code 2.1.358.

## Step 1: load a model that can call tools

Claude Code works by calling tools: it reads files, edits them and runs commands. The model's chat template must support
tool calls, and the model must be good at them.

- Choose an instruction-tuned model made for coding and tool use.
- Load it with a context window of 64,000 tokens or more. The first request alone is often 20,000 tokens. For a GGUF
  model (the llama.cpp file format), set the model's ceiling as described in
  [Model Management](/features/model-management#context-window).
- A GGUF model is the better choice for long sessions: it keeps the part of the prompt it has already read, so each step
  reads only what is new. Some models with a hybrid design, such as Qwen3.6, can do this only when the new prompt continues the
  old one exactly. At other steps they read the whole prompt again.

Note the model's name and its context length. Both are on the Models page.

## Step 2: point Claude Code at miServer

Add this to `~/.claude/settings.json`, with your server's address, the model's name and its context length:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://localhost:8000",
    "ANTHROPIC_AUTH_TOKEN": "any-text",
    "ANTHROPIC_MODEL": "your-loaded-model",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "your-loaded-model",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "65536"
  }
}
```

| Setting | Why |
|---|---|
| `ANTHROPIC_BASE_URL` | miServer's address, without `/v1` |
| `ANTHROPIC_AUTH_TOKEN` | Claude Code needs a value. miServer has no login and does not read it |
| `ANTHROPIC_MODEL` | The loaded model's name, exactly as miServer shows it |
| `ANTHROPIC_DEFAULT_HAIKU_MODEL` | Claude Code uses this name for background work, such as session titles |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | Claude Code cannot know your model's window. Without this it assumes a much larger one |

Instead of changing the names in Claude Code, you can add the names it sends to **Coding-agent model names** in miServer's
Settings. See [Coding Agents](/features/agent-endpoints#extra-model-names).

## Step 3: check the connection

```bash
curl http://localhost:8000/v1/messages \
  -H "content-type: application/json" \
  -d '{"model": "your-loaded-model", "max_tokens": 500, "messages": [{"role": "user", "content": "Say hello"}]}'
```

Then start `claude` in a project and ask for something small. The **Coding agents** card on the Monitoring page counts the
request.

## Working without an outside network

Add these two settings. The first stops Claude Code's own optional traffic. The second stops a check with an outside
service before it reads a web page.

```json
{
  "env": {
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"
  },
  "skipWebFetchPreflight": true
}
```

## What is different from the hosted service

- **Web search** runs on the vendor's service, so it is not available here.
- **Images and PDF files** cannot be read. When a tool reads one, the model gets a short note in its place, and the
  session goes on. An image or a PDF in your own message is refused. It stays in the conversation, so every later message is
  refused too: go back to before it with `/rewind`, or start again with `/clear`. To work with a PDF, ask Claude Code to turn
  it into text first, for example with `pdftotext`.
- **Reasoning** is not shown by default: Claude Code asks for it to be left out. The model still reasons, and that takes
  time and output tokens.
- **Effort** (`/effort`) changes something only if the model's chat template reads it.
- **A tool that the model's call format cannot express** is left out, and the others still work.
- **One request at a time** is the usual setting, so several sessions or subagents wait for each other. They also make the
  engine forget the prompt it was holding.

Whatever miServer could not use is named in the `X-miLLM-Ignored-Fields` response header. Claude Code always sends a few
such fields, so an entry there is not a fault.

## When something fails

| Message | What to do |
|---|---|
| `The model '...' is not loaded` | Use the name the message gives, or add Claude Code's name to **Coding-agent model names** |
| `No model is loaded` | Load a model, then send the request again. Claude Code does not wait for it. The same is said while a model is still loading |
| `prompt is too long: ...` | Claude Code compacts the conversation by itself and goes on. If it happens at once, the window is too small: load the model with a larger one |
| `overloaded_error` (status 529) | The queue is full, or the model is being unloaded. Claude Code waits and tries again |
| `The request has tools, and ...` | The model's template does not support tool calls. Load another model |
| `... is an image, and the loaded model ...`, or the same with `a PDF` | Your own message holds a file the model cannot read. Go back to before it with `/rewind` |
| `... does not match any of the expected tags` | The conversation holds something miServer does not know. Go back to before it with `/rewind` |

Each code is explained in [Coding-agent errors](/reference/error-codes#coding-agent-errors).
