---
sidebar_position: 6
title: Deploying the Rule Runner
description: "The rule-runner sidecar that runs operator code for rule signals: the Kubernetes container, its seccomp profile on the node, the Docker Compose service, its settings and how to check it"
---

# Deploying the Rule Runner

A rule set can name **operator code**: a `code_rule` signal whose code is a small Python
function, carried by its content hash. miServer never runs that code in its own process. It runs it in
the **rule runner**, a second process with no network, no secrets, no database and no graphics card. On
Kubernetes the runner is a sidecar container in the backend pod. On Docker Compose it is the
`rule-runner` service.

This page covers deploying the runner. What operator code does, and how its results are reported, is
in [Probe Monitors](../features/probe-monitors.md). The settings that bound each call are in
[Configuration](../reference/configuration.md).

:::info Nothing else depends on the runner
Chats never wait for operator code. A live response reports each code rule as pending (`skipped`,
reason `rule_worker_unavailable`), and the runner scores it after the response has been sent: the
stored result is revised in place, with the same `result_id`. Without a runner, code rules stay pending
and everything else is served as usual. Declarative rules (patterns, proximity and validators) run
inside the backend and do not use the runner.
:::

## How it works

- **The same image, a different command.** The runner is the backend image started with
  `python -m miserver.rules.runner_worker`. That command replaces the image's entrypoint, which would
  run database migrations.
- **One Unix socket.** The worker listens on `/run/millm-rules/runner.sock` (mode `0660`), in a
  directory both containers mount. The backend finds it through its `RULE_RUNNER_SOCKET` setting. The
  path keeps its old name on purpose: it is a frozen identifier.
- **A fresh sandbox per call.** Each call runs in a new WebAssembly instance of a published guest
  (a Python interpreter compiled to WebAssembly). The instance has a fuel limit, a memory cap and a
  deadline. It has no files, an empty environment, no network and a fixed clock. The worker returns
  only a count or a reason code to the backend, never text.
- **The guest is checked twice.** The image build downloads the guest from the address in the
  vendored runner contract (`docs/schemas/midataworks-runner-v1.json`) and keeps it only when its
  sha256 and size match the contract. It then precompiles it for the image's WebAssembly runtime. At
  start the worker checks the digest again. If the guest does not match, the worker stays up and answers
  every call `rule_worker_unavailable`. It never runs a guest it has not verified.
- **Its own seccomp filter.** Before it loads the guest, the worker installs its own seccomp filter
  (`miserver/rules/runner_seccomp.py`). The filter allows x86-64 system calls only, Unix sockets only,
  no `io_uring`, no new namespaces and no mount calls. If the filter cannot be installed (for example
  on a host that is not x86-64, or with no `libseccomp` in the image), the worker **fails closed**: it
  loads no guest and answers every call `rule_worker_unavailable`.
- **Signals.** The worker exits at once on `SIGTERM`, so a rollout does not wait out the grace period
  for it.

## Kubernetes

The runner is defined in `k8s/base/backend.yaml`, as the second container (`rule-runner`) of the
`miserver-backend` Deployment. You do not deploy it separately: `kubectl apply -k` (or your GitOps
tool) deploys it with the backend.

### What the manifest sets

| Setting | Value | Why |
|---|---|---|
| `image` | the backend image (`hitsai/miserver-backend`) | A Kustomize `images` pin moves both containers together |
| `command` | `python -m miserver.rules.runner_worker` | Replaces the migrating entrypoint |
| `env` | `RULE_RUNNER_SOCKET`, `RULE_RUNNER_BUNDLE_DIR=/app/runner-bundle`, `NVIDIA_VISIBLE_DEVICES=void` | No secret is set: no `DATABASE_URL`, `HF_TOKEN`, `SETTINGS_ENCRYPTION_KEY` or `WEIGHTS_TOKENS`. `void` hides every graphics card from the container |
| `securityContext` | `runAsNonRoot`, `runAsUser: 1001`, `runAsGroup: 1000`, `readOnlyRootFilesystem`, `allowPrivilegeEscalation: false`, `capabilities.drop: [ALL]` | It does not run as the backend's user (uid 1000), which owns the CUDA and torch files in the pod's shared memory. Its group is miServer's, so the backend can reach the `0660` socket |
| `seccompProfile` | `Localhost`, `profiles/millm-rule-runner.json` | Refuses internet and packet sockets for the whole container. See [the seccomp profile](#the-seccomp-profile-on-the-node) |
| `resources` | requests `cpu: 100m`, `memory: 256Mi`; limit `memory: 2Gi` | Two call slots at the worker's 512 MiB guest ceiling, plus the worker's own peak (about 745 MiB while it compiles the guest), fit under the limit |
| `volumeMounts` | the `rule-runner-socket` volume at `/run/millm-rules` | Its only volume |

The pod around it sets:

- `automountServiceAccountToken: false`. Neither container talks to the Kubernetes API, so neither
  holds a token.
- A `rule-runner-socket` volume: an `emptyDir` with `medium: Memory` and `sizeLimit: 1Mi`, shared
  by the two containers and by nothing else.
- On the `miserver-backend` Service, `publishNotReadyAddresses: true`. A pod is Ready only when
  **every** container is ready. Without this, a runner that cannot start, crash-loops or is
  OOM-killed would remove miServer's only endpoint and take the whole API down. With it, chats keep
  being served and code rules stay pending. The Deployment's availability and your GitOps tool's
  health still show the failed sidecar.

The runner shares the pod's network namespace, so a NetworkPolicy cannot keep it off the network.
Two seccomp filters do that instead: the node profile below and the worker's own filter.

:::warning The opt-in `hostipc` component
`k8s/components/hostipc` (off by default; it lets a miForge trainer share the served weights) sets
`hostIPC: true` on the **pod**, so the runner shares the host's IPC namespace while it is on. Its uid
(1001) cannot open the backend's owner-only CUDA files, and the guest has no system calls to reach
IPC with. This is recorded in the manifest.
:::

### The seccomp profile on the node

The container's `Localhost` profile is a file the **kubelet** reads from the node. Its source is
`k8s/seccomp/millm-rule-runner.json` in the repository. It allows by default, names x86-64 as its only
architecture, and refuses with `EPERM`:

- `socket` and `socketpair` for `AF_INET`, `AF_INET6`, `AF_NETLINK` and `AF_PACKET` (`AF_UNIX` is allowed);
- `io_uring_*`, the mount API (`mount`, `umount2`, `pivot_root`, `fsopen`, `fsmount`, `move_mount`, …),
  `unshare`, `setns`, and `clone` with any new-namespace flag;
- the privileged calls: `ptrace`, `bpf`, `kexec_*`, kernel modules, keyrings, `userfaultfd`,
  `perf_event_open` and others.

It refuses `clone3` with `ENOSYS`, so the C library falls back to `clone`, whose flags a filter can read.

Install it on every node that can run the backend pod **before** the first deploy, and again whenever
the repository's copy changes:

```bash
# On the GPU node. <kubelet-root> is the kubelet's --root-dir:
#   /var/lib/kubelet on a standard kubelet,
#   /var/snap/microk8s/common/var/lib/kubelet on MicroK8s.
sudo mkdir -p <kubelet-root>/seccomp/profiles
sudo cp k8s/seccomp/millm-rule-runner.json <kubelet-root>/seccomp/profiles/millm-rule-runner.json
sudo sha256sum <kubelet-root>/seccomp/profiles/millm-rule-runner.json
sha256sum k8s/seccomp/millm-rule-runner.json   # in your checkout: the two must match
```

The file name keeps its old spelling on purpose: it is a frozen identifier, and the manifest names it.

**If the node lacks the file,** the `rule-runner` container cannot start (`CreateContainerError`), and
the pod shows `1/2` ready. The backend keeps serving (see `publishNotReadyAddresses` above), and code
rules stay pending until the runner starts. The kubelet keeps retrying the container, so it should start
once the file is in place (not verified on this deployment). Deleting the pod also works, but the
Deployment's `Recreate` strategy then restarts the backend, which unloads the served model. Check for
running GPU work first.

:::note Verified on the reference cluster
On 2026-10-24 the profile was installed on the MicroK8s GPU node under the path above (sha256
`6ec9526b…`, the repository's copy). The sidecar became Ready, and `Seccomp: 2` (filter mode) read
inside it. From inside `rule-runner`, every IPv4 and IPv6 socket was refused at `socket()` with
`EPERM`: public addresses, the backend's port, PostgreSQL and cluster DNS. The same connections
succeeded from the `backend` container in the same pod. On 2026-10-25, stopping the runner left
generation unaffected and code rules pending, and its restart scored them again. The standard kubelet
path above has not been tried on this deployment.
:::

### Check it

```bash
# Both containers ready
kubectl get pods -n miserver -l app=miserver-backend      # READY 2/2

# The worker's own filter, the guest and the socket
kubectl logs -n miserver deployment/miserver-backend -c rule-runner --tail=20
#   INFO miserver.rule_runner rule_runner_seccomp_installed filters=…
#   INFO miserver.rule_runner rule_runner_listening status=ok

# The kernel applies a filter to the worker (2 = filter mode)
kubectl exec -n miserver deployment/miserver-backend -c rule-runner -- grep Seccomp /proc/1/status
```

The status on the `rule_runner_listening` line is one of these:

| Status | Meaning | Fix |
|---|---|---|
| `ok` | The filter is installed and the guest is verified. The runner serves | — |
| `seccomp_unavailable` | The worker could not install its own filter (the log line before it says `rule_runner_seccomp_refused` with a code, for example `not_x86_64`). It loads no guest | Run on an x86-64 node; use the published image, which carries `libseccomp2` |
| `bundle_mismatch` | The guest in the image is absent or is not the one the contract names (`rule_runner_bundle_refused detail=…`) | Rebuild the image; the build must reach the guest's download address |

miServer's API reports the same status in the `rule_runner` block of `GET /api/health/detailed`, read
from the worker's own health answer: `{"state": "ok", "reason": null}` when it serves;
`{"state": "refused", "reason": "<status>"}` with one of the statuses above when it is failing closed
(a status that is not one such word reads `rule_error`, so nothing else from the worker is passed on);
`{"state": "unreachable", "reason": "rule_worker_unavailable"}` when the socket does not answer within a
second. The block never changes the endpoint's overall `status`: code rules run after the response, so
a missing runner leaves them pending and nothing else.

```bash
curl -s http://k8s-miserver.yourdomain.com/api/health/detailed | python3 -c "import json,sys; print(json.load(sys.stdin)['rule_runner'])"
```

For the cause, read the containers' logs. In the backend container's log, `rule_runner_unreachable` means the socket could not
be reached, and `rule_code_disabled_below_floor` at startup means a per-call setting sits below the
runner contract's floor, so code rules are not run.

### Run without operator code

If you do not import rule sets with operator code, the runner is idle: it costs one idle process and
its memory request. To leave it out, remove the `rule-runner` container from your copy of
`backend.yaml`. Code rules then stay pending (`rule_worker_unavailable`), and nothing else changes.
miServer's own manifest tests (`tests/unit/test_rule_runner_manifest.py`) expect the container, so make
this change in your own overlay, not in `k8s/base`.

## Docker Compose

`docker-compose.yml` runs the runner as its own service, `rule-runner`, next to `api`:

| Key | Value |
|---|---|
| `build` | the same `Dockerfile` as `api` |
| `entrypoint` | `python -m miserver.rules.runner_worker` (the image's entrypoint would run migrations) |
| `user` | `1001:1000` (not the API's uid; miServer's group, for the socket) |
| `read_only`, `cap_drop`, `security_opt` | `true`; `[ALL]`; `no-new-privileges:true` and `seccomp=./k8s/seccomp/millm-rule-runner.json` |
| `network_mode` | `none`: the container has no network interface but loopback |
| `environment` | `RULE_RUNNER_SOCKET`, `RULE_RUNNER_BUNDLE_DIR=/app/runner-bundle`, `NVIDIA_VISIBLE_DEVICES=void` |
| `volumes` | `rule_runner_socket:/run/millm-rules` only (the named volume `millm-rule-runner-socket`) |

The `api` service mounts the same volume and sets the same `RULE_RUNNER_SOCKET`. The image creates
`/run/millm-rules` group-writable for miServer's group, and a new named volume copies that ownership,
so the worker can create its socket there. Under Compose the seccomp profile is read by Docker from
your checkout; nothing is installed on the host.

`docker compose up -d` starts the runner with the rest of the stack. Check it with:

```bash
docker compose ps rule-runner
docker compose logs rule-runner --tail=20     # rule_runner_listening status=ok
```

To run without it, stop the service (`docker compose stop rule-runner`). As on Kubernetes, code rules
then stay pending and nothing else changes.

:::caution Not verified end to end under Compose
The service's keys are pinned by `tests/unit/test_rule_runner_manifest.py`, and the runner's separate
uid and socket permissions were checked in Docker on 2026-10-24: the API's uid connected and got a
count, and another uid was refused. A whole Compose stack running a code rule has not been recorded,
and neither has Compose resolving the profile's relative path. Check `docker compose logs rule-runner`
after your first start.
:::

## Settings

The worker reads **only** `RULE_RUNNER_*` environment variables. It never reads miServer's settings,
an `.env` file, the database or a secret. Set them on the runner container or service, not on the
backend.

| Variable | Default | Meaning |
|---|---|---|
| `RULE_RUNNER_SOCKET` | `/run/millm-rules/runner.sock` | Where the worker listens. Must equal the backend's `RULE_RUNNER_SOCKET` |
| `RULE_RUNNER_BUNDLE_DIR` | `/app/runner-bundle` | Where the image keeps the verified guest |
| `RULE_RUNNER_SLOTS` | `2` | Calls run at once. Each slot can use up to `RULE_RUNNER_MAX_MEMORY_BYTES`, so raise the container's memory limit with it |
| `RULE_RUNNER_MODULE_CACHE` | `64` | Code documents kept in memory, by hash. A restarted worker has none, and the backend re-sends a document once when asked |
| `RULE_RUNNER_MAX_SOURCE_BYTES` | `1048576` (1 MiB) | The largest code document the worker accepts |
| `RULE_RUNNER_MAX_MEMORY_BYTES` | `536870912` (512 MiB) | The most memory a caller may ask for one call |
| `RULE_RUNNER_MAX_OUTPUT_BYTES` | `65536` | The longest reply a caller may ask for |
| `RULE_RUNNER_MAX_WALL_MS` | `60000` | The longest wall time a caller may ask for |
| `RULE_RUNNER_MAX_CALL_FUEL`, `RULE_RUNNER_MAX_LOAD_FUEL`, `RULE_RUNNER_MAX_PRELUDE_FUEL`, `RULE_RUNNER_MAX_INPUT_CODE_POINTS` | 2³⁵, 2³¹, 2³¹, 2²⁰ | The most fuel and input a caller may ask for |

Each value must be a positive integer. The `MAX_` values are **ceilings**: the most the backend may ask
for. The **floor** comes from the runner contract, and the worker refuses a call below it
(`limit_below_floor`) or above a ceiling (`limit_above_ceiling`). What the backend actually asks for
each call is set on the **backend**: `RULE_CODE_CALL_WALL_MS`, `RULE_CODE_CALL_MEMORY_MIB`,
`RULE_CODE_CALL_OUTPUT_BYTES` and `RULE_CODE_CALLS_PER_REQUEST` (see
[Configuration](../reference/configuration.md)). Fuel and input length are the contract's floor exactly.

## Troubleshooting

| Symptom | Check | Fix |
|---|---|---|
| Backend pod `1/2`, `rule-runner` in `CreateContainerError` | `kubectl describe pod -n miserver -l app=miserver-backend` names the seccomp profile | Install the profile on the node ([above](#the-seccomp-profile-on-the-node)). The kubelet retries the container. Deleting the pod restarts the backend and unloads the model |
| `rule-runner` restarts with `OOMKilled` | `kubectl describe pod`; the slot count and memory ceiling | Keep `RULE_RUNNER_SLOTS` × `RULE_RUNNER_MAX_MEMORY_BYTES` plus about 768 MiB under the container's memory limit |
| Every code rule stays `rule_worker_unavailable` | The `rule-runner` log's `status=`; the backend log for `rule_runner_unreachable` | See the status table in [Check it](#check-it). The two containers must name the same socket |
| `kubectl rollout status deployment/miserver-backend` never finishes | `kubectl get pods`: the runner is not ready | As in the first row. The API answers while you fix it |
| The image build fails while fetching the guest | The build log names the sha256 or size | The build machine must reach the guest's address in `docs/schemas/midataworks-runner-v1.json`. A different file is refused, never kept |
