"""Train S-6, DETECT-SCHEMAS: each image's change-detection rule covers everything its Dockerfile copies.

`docker-images.yml`'s `detect` step builds an image only when a changed path matches that image's `paths_for` rule
(`git diff --name-only <published revision> <commit> | grep -qE "$(paths_for <image>)"`). A file the Dockerfile copies
that the rule does not match can change without a build: the pod keeps serving the old bytes while every run is green.
That happened with `docs/schemas/` (board, 2026-11-29 18:40 ET): the backend reads `probe-definition-v1.json`,
`behaviour-verdict-cases.json` and `midataworks-runner-v1.json` from it at runtime, and a push that only re-vendored
one of them built nothing.

Nothing here is listed by hand. For every image in the detect step's `ALL`:

* the build context and Dockerfile come from the build job's own `img` step, run in bash;
* the rule comes from the detect step's own `paths_for`, run in bash and applied with `grep -E` as the step applies it;
* the required paths are DERIVED from the Dockerfile: every tracked file under each `COPY`/`ADD` source (resolved in the
  build context, globs expanded, `--from=` stage copies skipped), plus the Dockerfile and the context's `.dockerignore`.

The check is conservative: it does not apply `.dockerignore`, so it may ask the rule to cover a file the image leaves out
(an extra build, never a missed one).

The S-6 review added the other direction (a rule matches no tracked path its image is not built from, so it cannot
roll a pod on a push that changed nothing in it) and pins the parser itself on a fixture of every `COPY`/`ADD` form,
`RUN --mount` bind mounts included, because the real Dockerfiles use only the plain form and a parser that dropped
a second source or a continued line left every other test green.

Controls (S-6 build record): drop `docs/schemas/` from the backend rule, or add `COPY README.md /app/` to the Dockerfile,
or build admin-ui from the repository root, and `test_every_copied_path_is_in_its_images_rule` goes red.
"""

from __future__ import annotations

import functools
import glob
import json
import os
import re
import shlex
import subprocess
from pathlib import Path, PurePosixPath

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
WORKFLOW = REPO / ".github" / "workflows" / "docker-images.yml"
BASE_PATH = "/usr/bin:/bin"
#: Directories a filesystem walk (used only when git cannot list the tracked files) never enters.
WALK_PRUNE = frozenset({".git", "node_modules", "__pycache__", ".venv", "venv", "dist"})


def _steps() -> dict[str, dict]:
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    return {s.get("id") or s.get("name"): s for j in jobs.values() for s in j.get("steps", [])}


def _bash(script: str, **env: str) -> str:
    return subprocess.run(
        ["bash", "-c", script],
        env={"PATH": BASE_PATH, **env},
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def _images() -> list[str]:
    run = _steps()["detect"]["run"]
    line = re.search(r"^ *ALL=\(.*\)$", run, flags=re.M)
    assert line, "ALL=(...) not found in the detect step"
    images = _bash(line.group(0).strip() + '\nprintf "%s\\n" "${ALL[@]}"').split()
    assert images, "the detect step's ALL is empty"
    return images


def _paths_for(image: str) -> str:
    run = _steps()["detect"]["run"]
    fn = re.search(r"^ *paths_for\(\) \{.*?^ *\}$", run, flags=re.M | re.S)
    assert fn, "paths_for() not found in the detect step"
    regex = _bash(fn.group(0) + f'\npaths_for "{image}"').strip()
    assert regex and regex != "^$", f"paths_for {image} gave {regex!r}"
    return regex


def _build_params(image: str, tmp_path: Path) -> dict[str, str]:
    """The build job's `img` step, run for `image` as Actions would run it."""
    run = _steps()["img"]["run"].replace("${{ matrix.name }}", image)
    out = tmp_path / f"img-{image}"
    _bash(run, GITHUB_OUTPUT=str(out))
    return dict(line.split("=", 1) for line in out.read_text().splitlines() if "=" in line)


def _instructions(dockerfile: Path) -> list[str]:
    """The Dockerfile's instructions, one per entry: comments dropped, continuation lines joined."""
    out, cur = [], ""
    for raw in dockerfile.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not cur and (not line or line.startswith("#")):
            continue
        if cur and (not line or line.startswith("#")):
            # Docker drops a comment, and an empty line, inside a continued instruction; the instruction goes on.
            # Ending it here instead read `COPY a b \` + `` + `c ./` as `COPY a b` (S-6 review, F2).
            continue
        if line.endswith("\\"):
            cur += line[:-1] + " "
            continue
        out.append(cur + line)
        cur = ""
    if cur:
        out.append(cur)
    return out


def _split(text: str) -> tuple[str, str]:
    """The first word and the rest, split on any whitespace as Docker splits (a tab after `COPY` is a separator)."""
    head, *tail = text.strip().split(None, 1)
    return head, (tail[0] if tail else "")


def _flags(rest: str) -> tuple[list[str], str]:
    flags = []
    while rest.startswith("--"):
        flag, rest = _split(rest)
        flags.append(flag)
    return flags, rest


def _bind_mount_sources(rest: str) -> list[str]:
    """`RUN --mount=...` sources read from the build context: a bind mount (the default type) with no `from=`.

    A `RUN --mount=type=bind,source=x` puts context files into a build step without any `COPY`, so a rule derived from
    `COPY` lines alone would miss them (S-6 review, F2). No `source` means the whole context."""
    out = []
    for flag in _flags(rest)[0]:
        if not flag.startswith("--mount="):
            continue
        opts = dict(
            kv.split("=", 1) if "=" in kv else (kv, "")
            for kv in flag.removeprefix("--mount=").split(",")
        )
        if opts.get("type", "bind") == "bind" and "from" not in opts:
            out.append(opts.get("source") or opts.get("src") or ".")
    return out


def copy_sources(dockerfile: Path) -> list[str]:
    """Every `COPY`/`ADD` source the build context supplies (stage and image copies, `--from=`, are skipped), and
    every context bind mount of a `RUN`."""
    sources = []
    for ins in _instructions(dockerfile):
        keyword, rest = _split(ins)
        if keyword.upper() == "RUN":
            sources += _bind_mount_sources(rest)
            continue
        if keyword.upper() not in ("COPY", "ADD"):
            continue
        assert "<<" not in rest, f"a heredoc {keyword} is not handled by this test: {ins!r}"
        flags, rest = _flags(rest)
        if any(f.startswith("--from=") for f in flags):
            continue
        # The exec (JSON array) form, else the whitespace-separated form.
        args = json.loads(rest) if rest.startswith("[") else shlex.split(rest)
        assert len(args) >= 2, f"{keyword} with no source: {ins!r}"
        for src in args[:-1]:
            assert not re.match(r"^[a-z]+://|^git@", src), (
                f"{keyword} from outside the context: {ins!r}"
            )
            sources.append(src)
    return sources


@functools.cache
def _tracked() -> tuple[str, ...]:
    proc = subprocess.run(["git", "ls-files", "-z"], cwd=REPO, capture_output=True)
    if proc.returncode == 0 and proc.stdout:
        return tuple(p for p in proc.stdout.decode().split("\0") if p)
    found = []
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in WALK_PRUNE]
        found += [Path(root, f).relative_to(REPO).as_posix() for f in files]
    return tuple(found)


def _under(rel: str) -> list[str]:
    """Tracked repo-relative files at `rel` (a file) or below it (a directory)."""
    rel = rel.rstrip("/")
    if rel in ("", "."):
        return list(_tracked())
    return [p for p in _tracked() if p == rel or p.startswith(rel + "/")]


def resolve_source(context: Path, src: str) -> list[str]:
    """The tracked repo-relative files one `COPY` source brings in from `context`."""
    pattern = str(context / src.lstrip("/"))
    # include_hidden: Docker's `*` matches a leading dot (Go's filepath.Match); Python's does not by default.
    hits = glob.glob(pattern, include_hidden=True) if glob.has_magic(src) else [pattern]
    files = []
    for hit in hits:
        norm = os.path.normpath(hit)
        # Docker refuses a source outside the context; a test that resolved one would cover the wrong file.
        assert not os.path.relpath(norm, context).startswith(".."), (
            f"COPY {src} leaves the context {context}"
        )
        rel = os.path.relpath(norm, REPO)
        files += _under(Path(rel).as_posix())
    # A source that brings in no tracked file is a typo, a build-time path, or a parse this test got wrong; none can be
    # checked against the rule, so it fails here (in the helper, where the parser tests reach it).
    assert files, f"COPY {src} resolves to no tracked file in {context}"
    return files


def required_paths(context: Path, dockerfile: Path) -> dict[str, list[str]]:
    """{what requires it: the tracked repo-relative files it brings into the image}."""
    out = {f"COPY {src}": resolve_source(context, src) for src in copy_sources(dockerfile)}
    out["the Dockerfile"] = _under(dockerfile.relative_to(REPO).as_posix())
    for what, ignore in ignore_files(context, dockerfile).items():
        if ignore.exists():
            out[what] = _under(ignore.relative_to(REPO).as_posix())
    return out


def ignore_files(context: Path, dockerfile: Path) -> dict[str, Path]:
    """The ignore files that decide what each `COPY` brings in. BuildKit reads `<Dockerfile>.dockerignore` beside the
    Dockerfile in preference to the context's `.dockerignore`, so either one changing changes the image."""
    return {
        "the Dockerfile's own .dockerignore": dockerfile.with_name(
            dockerfile.name + ".dockerignore"
        ),
        "the context's .dockerignore": context / ".dockerignore",
    }


def _unmatched(regex: str, paths: list[str]) -> list[str]:
    """The paths `grep -E regex` does not match, as the detect step applies it."""
    proc = subprocess.run(
        ["grep", "-vE", regex], input="\n".join(paths) + "\n", capture_output=True, text=True
    )
    assert proc.returncode in (0, 1), proc
    return [p for p in proc.stdout.splitlines() if p]


@pytest.mark.parametrize("image", _images())
def test_every_copied_path_is_in_its_images_rule(image, tmp_path):
    params = _build_params(image, tmp_path)
    context = (REPO / params["context"]).resolve()
    dockerfile = (REPO / params["dockerfile"]).resolve()
    assert context.is_dir() and dockerfile.is_file(), params
    regex = _paths_for(image)
    required = required_paths(context, dockerfile)
    empty = [what for what, files in required.items() if not files]
    assert not empty, f"{image}: these resolve to no tracked file in {context}: {empty}"
    missed = {what: _unmatched(regex, files) for what, files in required.items()}
    missed = {what: files[:5] for what, files in missed.items() if files}
    assert not missed, (
        f"{image}'s rule {regex!r} misses paths its image is built from, so a change to them builds nothing: {missed}"
    )


def test_the_parser_reads_every_copy_instruction():
    """Fail-closed: every COPY/ADD line of each Dockerfile is read (none lost to a layout the parser did not expect),
    and the backend's known runtime inputs are among the derived sources."""
    for dockerfile in (REPO / "Dockerfile", REPO / "admin-ui" / "Dockerfile"):
        text = dockerfile.read_text(encoding="utf-8")
        lines = re.findall(r"^\s*(?:COPY|ADD)\s", text, flags=re.M | re.I)
        parsed = [i for i in _instructions(dockerfile) if _split(i)[0].upper() in ("COPY", "ADD")]
        assert len(lines) == len(parsed) >= 2, (dockerfile, len(lines), len(parsed))
    backend = {PurePosixPath(s).as_posix().rstrip("/") for s in copy_sources(REPO / "Dockerfile")}
    assert {"docs/schemas", "miserver", "alembic.ini"} <= backend, backend


@pytest.mark.parametrize("image", _images())
def test_no_rule_matches_a_path_its_image_is_not_built_from(image, tmp_path):
    """S-6 review (F3): the other direction. Over the tracked tree, each rule matches exactly the files its image is
    built from. A rule that matches more rebuilds the image, and rolls its pod, on a push that changed nothing in it:
    with the caret dropped, the backend rule matched `admin-ui/Dockerfile`, and every test stayed green. A tracked
    file the rule matches but no `COPY` reads is either narrowed out of the rule or, if the image does read it,
    a `COPY` this test should see. Also the matcher's own control: `_unmatched` that answered nothing would make the
    test above vacuous, and here it reads every tracked file as matched."""
    params = _build_params(image, tmp_path)
    context = (REPO / params["context"]).resolve()
    dockerfile = (REPO / params["dockerfile"]).resolve()
    required = {f for files in required_paths(context, dockerfile).values() for f in files}
    tracked = list(_tracked())
    matched = set(tracked) - set(_unmatched(_paths_for(image), tracked))
    assert matched - required == set(), (
        f"{image}'s rule matches tracked paths its image is not built from: {sorted(matched - required)[:10]}"
    )
    assert required <= matched, sorted(required - matched)[:10]
    assert len(matched) < len(tracked), f"{image}'s rule matches every tracked file"


_FORMS = """\
# syntax=docker/dockerfile:1
FROM python:3.13-slim AS base
COPY one.txt two.txt /app/
COPY\tthree.txt /app/
copy four.txt /app/
COPY --chown=1000:1000 --chmod=0644 five.txt /app/
COPY --link six/ /app/six/
COPY ["seven.txt", "eight.txt", "/app/"]
COPY --chown=1000 ["nine.txt", "/app/"]
COPY ten.txt \\
     # a comment inside the continuation
     eleven.txt \\

     /app/
ADD twelve.tar.gz /app/
COPY --from=base /app/one.txt /elsewhere/
COPY --from=python:3.13 /usr/bin/python3 /usr/bin/
RUN --mount=type=bind,source=thirteen.sh,target=/t.sh sh /t.sh
RUN --mount=type=cache,target=/root/.cache pip install x
RUN --mount=type=bind,from=base,source=/app,target=/b true
RUN --mount=target=/whole true
RUN echo plain
ONBUILD COPY never.txt /app/
"""


def test_the_parser_reads_every_form(tmp_path):
    """S-6 review (F2): the parser on every `COPY`/`ADD` form, exactly. The real Dockerfiles use only the plain form,
    so a parser that dropped a second source, a JSON form, a continued line or a flagged copy passed every other test
    here (mutations P1, P2, P14, P15, P17)."""
    df = tmp_path / "Dockerfile"
    df.write_text(_FORMS)
    assert copy_sources(df) == [
        "one.txt",
        "two.txt",
        "three.txt",
        "four.txt",
        "five.txt",
        "six/",
        "seven.txt",
        "eight.txt",
        "nine.txt",
        "ten.txt",
        "eleven.txt",
        "twelve.tar.gz",
        "thirteen.sh",
        ".",
    ]


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("ADD https://example.org/x.tgz /app/", "outside the context"),
        ("ADD git@github.com:o/r.git /app/", "outside the context"),
        ("COPY <<EOF /app/x\nhello\nEOF", "heredoc"),
        ("COPY /app/", "no source"),
    ],
)
def test_the_parser_refuses_what_it_cannot_check(tmp_path, line, message):
    df = tmp_path / "Dockerfile"
    df.write_text(f"FROM scratch\n{line}\n")
    with pytest.raises(AssertionError, match=message):
        copy_sources(df)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("../README.md", "leaves the context"),
        ("not-a-tracked-file.txt", "resolves to no tracked file"),
    ],
)
def test_a_source_that_cannot_be_checked_fails(source, message):
    """A source outside the context, or one that brings in no tracked file, fails in the helper the derived test relies
    on, not silently as an empty requirement (mutations P7, P13)."""
    with pytest.raises(AssertionError, match=message):
        resolve_source(REPO / "admin-ui", source)


def test_a_glob_matches_as_docker_matches():
    """Docker's `*` matches a leading dot, so `*ockerignore` copies `.dockerignore`; a directory copies every tracked
    file below it."""
    assert resolve_source(REPO, "*ockerignore") == [".dockerignore"]
    assert resolve_source(REPO, "/docs/schemas/") == resolve_source(REPO, "docs/schemas")
    assert "docs/schemas/probe-definition-v1.json" in resolve_source(REPO, "docs/schemas/")
    assert set(resolve_source(REPO / "admin-ui", "package*.json")) == {
        "admin-ui/package.json",
        "admin-ui/package-lock.json",
    }


def test_the_dockerfile_and_its_ignore_files_are_required():
    """Mutations P10 and P11: the Dockerfile and the context's `.dockerignore` are each a requirement of their own."""
    required = required_paths(REPO, REPO / "Dockerfile")
    assert required["the Dockerfile"] == ["Dockerfile"]
    assert required["the context's .dockerignore"] == [".dockerignore"]
    # Neither image has a Dockerfile-specific ignore file today; the helper still names it (mutation N7).
    assert ignore_files(REPO / "admin-ui", REPO / "admin-ui" / "Dockerfile") == {
        "the Dockerfile's own .dockerignore": REPO / "admin-ui" / "Dockerfile.dockerignore",
        "the context's .dockerignore": REPO / "admin-ui" / ".dockerignore",
    }


def test_every_image_has_build_parameters(tmp_path):
    for image in _images():
        params = _build_params(image, tmp_path)
        assert params.get("context") and params.get("dockerfile"), (image, params)
        assert (REPO / params["dockerfile"]).is_file(), (image, params)


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        # The defect: a re-vendored schema alone built nothing.
        ("docs/schemas/probe-definition-v1.json", ["backend"]),
        (".dockerignore", ["backend"]),
        ("alembic.ini", ["backend"]),
        # Controls: paths no image copies still build nothing.
        ("docs/other.md", []),
        ("manual/docs/index.md", []),
        ("README.md", []),
    ],
)
def test_the_detect_step_builds_on_a_copied_path_alone(tmp_path, changed, expected):
    """The whole detect step, run against a two-commit history whose only change is `changed`, with both images
    published from the first commit (the registry answered by test_image_targets' fake curl)."""
    from tests.unit.deploy.test_image_targets import _all, _detect, _git

    repo = tmp_path / "repo"
    for rel in (changed, "admin-ui/x.ts"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / changed).write_text("2\n")
    _git(repo, "commit", "-q", "-am", f"change {changed}")
    images, log = _detect(repo, tmp_path, _all(base))
    assert images == expected, log
