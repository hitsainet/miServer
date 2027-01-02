---
sidebar_position: 14
title: Coding Agents
description: "Serving coding agents such as Claude Code and Codex: how to connect, which model answers, the counts on the Monitoring page, and what an agent is refused"
---

# Coding Agents

miServer can serve a coding agent with the model you have loaded:

| Agent | Address | How to connect |
|---|---|---|
| Claude Code | `/v1/messages` | [Claude Code with Your Own Model](/tutorials/claude-code) |
| Codex | `/v1/responses` | [Codex with Your Own Model](/tutorials/codex) |

`/v1/messages/count_tokens` gives the number of tokens a request would take, without answering it.

## Which model answers

Always the model that is loaded. An agent's request never loads, unloads or changes a model.

- A request that names the loaded model is answered by it.
- A request that names another model is refused with `AGENT_MODEL_UNKNOWN`, and the message gives the loaded model's
  name.
- With no model loaded, the request is refused with `AGENT_NO_MODEL`, and the agent is told not to retry. Codex still
  tries again for about half a minute.

### Extra model names

An agent sends a model name from its own settings, often one you cannot load here. To let that name mean "the loaded
model", open **Settings**, find **Coding-agent model names** (`AGENT_MODEL_NAMES`) under "Serving and requests", and
add it. Write one name per line, up to 256 names of up to 64 characters.

Each name answers as the loaded model. It does not load anything, and the answer gives the name of the model that
really served it. The list is empty by default.

When an AI agent asks to change this list, the change waits for you on the [Approvals page](./approvals.md).

## The counts on the Monitoring page

The **Coding agents** card on the Monitoring page is there with or without a loaded model. It shows, since miServer started:

| Shown | Meaning |
|---|---|
| Requests | Requests per address, with the errors by code |
| Tool calls that did not fit the tool's schema | The tool's name, the schema rule that was broken, and how often. The call was still delivered to the agent, which decides what to do with it |
| Prompt tokens | How many were sent, how many the engine had to read, and how many it still held from the request before |
| Extra model names | The names in force |

"Not measured" means that the engine does not report the number. It is not zero.

The counts are kept in memory: a restart clears them. At most 200 tool names are counted separately, and the rest are
counted together as `other`. The card never shows text from a prompt or an answer.

The same counts are at `GET /api/agent-endpoints/status`:

```bash
curl http://localhost:8000/api/agent-endpoints/status
```

## When a request is refused

The codes and what to do about each are in [Coding-agent errors](../reference/error-codes.md#coding-agent-errors).
