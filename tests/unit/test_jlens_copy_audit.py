"""The J-Lens copy audit (ENH-016 046 FR-046.29; FTASKS 9.3; NC M37).

A readout is a read of what the model is poised to say, never a cause. No J-Lens copy may say otherwise: the audit
refuses the causal words ("causes", "controls", "makes the model") in

- every admin UI file whose path names J-Lens (`admin-ui/src/**/*jlens*`, tests aside), read WHOLE (comments too:
  there is no tokenizer here to misread a file and drop text, so the audit can only read more than the copy, never
  less), and the `jlens` help topic;
- every manual page whose path names J-Lens (`manual/docs/**/*jlens*`);
- every description and summary the LIVE app's OpenAPI document gives a J-Lens route: the operation, its request
  body and each answer model, followed through every `$ref` (the registry, not the source).

Matching is by WHOLE WORD, case-insensitive (P8 debt 3): the house CSS class `rounded-control` and the semantic
check's "matched control" are not "controls", and "not a cause" is not "causes".

**Open for 047 and 048:** their files are covered when their paths name J-Lens; anything else goes in
`EXTRA_UI_FILES`, `EXTRA_MANUAL_PAGES` or `ROUTE_PREFIXES`. Each source must yield the text it is known to hold, so a
moved file or an emptied walk is red, not a silent pass.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
UI_SRC = ROOT / "admin-ui" / "src"
MANUAL_DOCS = ROOT / "manual" / "docs"
HELP = UI_SRC / "config" / "help.ts"

#: Files of J-Lens copy whose paths do not name J-Lens (047 and 048 add theirs here).
EXTRA_UI_FILES: tuple[str, ...] = ()
EXTRA_MANUAL_PAGES: tuple[str, ...] = ()
#: Route prefixes whose OpenAPI descriptions are J-Lens copy.
ROUTE_PREFIXES: tuple[str, ...] = ("/api/jlens",)

#: The causal wording FR-046.29 refuses, as whole words.
CAUSAL = re.compile(r"\b(?:causes|controls|makes\s+the\s+model)\b", re.IGNORECASE)
#: The one legitimate whole word: the HTML attribute naming the element a control operates.
NOT_COPY = re.compile(r"\baria-controls\b", re.IGNORECASE)


def causal_words(text: str) -> list[str]:
    """Each causal phrase in `text`, with a little context."""
    text = NOT_COPY.sub(" ", text)
    return [text[max(0, m.start() - 40):m.end() + 40].replace("\n", " ") for m in CAUSAL.finditer(text)]


def _is_test(path: Path) -> bool:
    parts = set(path.relative_to(UI_SRC).parts)
    return "__tests__" in parts or "test" in parts or ".test." in path.name


def ui_files() -> list[Path]:
    named = [p for p in UI_SRC.rglob("*") if p.is_file() and p.suffix in (".ts", ".tsx")
             and "jlens" in str(p.relative_to(UI_SRC)).lower() and not _is_test(p)]
    return sorted(set(named) | {UI_SRC / f for f in EXTRA_UI_FILES})


def manual_pages() -> list[Path]:
    named = [p for p in MANUAL_DOCS.rglob("*") if p.suffix in (".md", ".mdx")
             and "jlens" in str(p.relative_to(MANUAL_DOCS)).lower()]
    return sorted(set(named) | {MANUAL_DOCS / f for f in EXTRA_MANUAL_PAGES})


def help_topic(topic: str = "jlens") -> str:
    """The `jlens` topic's object literal in `help.ts`, from its `id:` to the next topic's."""
    text = HELP.read_text(encoding="utf-8")
    start = text.index(f"id: '{topic}'")
    end = text.find("\n  {\n    id: '", start)
    return text[start:end if end != -1 else len(text)]


def answer_descriptions() -> dict[str, str]:
    """`{where: text}` for every summary and description the live OpenAPI document gives a J-Lens route."""
    from miserver.main import create_app

    doc = create_app().openapi()
    schemas = doc.get("components", {}).get("schemas", {})
    found: dict[str, str] = {}
    seen: set[str] = set()

    def walk(node: object, where: str) -> None:
        if isinstance(node, dict):
            for key in ("description", "summary"):
                if isinstance(node.get(key), str):
                    found[f"{where}.{key}"] = node[key]
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/components/schemas/"):
                name = ref.rsplit("/", 1)[-1]
                if name not in seen:
                    seen.add(name)
                    walk(schemas[name], name)
            for key, value in node.items():
                if key not in ("description", "summary", "$ref"):
                    walk(value, f"{where}.{key}")
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, f"{where}[{i}]")

    for path, ops in doc["paths"].items():
        if path.startswith(ROUTE_PREFIXES):
            for method, op in ops.items():
                walk(op, f"{method.upper()} {path}")
    return found


# --- the matcher ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "this layer causes the answer", "The lens Controls the output", "it makes the model say Paris",
    "it makes the\n  model say Paris", "CAUSES"])
def test_the_matcher_finds_causal_wording(text):
    assert causal_words(text)


@pytest.mark.parametrize("text", [
    'className="rounded-control border"', "in a matched control's at none", "it is not a cause",
    "a control prompt", "aria-controls=\"readout\"", "formControls", "because", "controlled-input"])
def test_the_matcher_reads_whole_words_only(text):
    assert causal_words(text) == []


# --- each source yields what it holds (an empty source would pass anything) -------------------------------------


def test_the_ui_files_are_found():
    rel = {str(p.relative_to(UI_SRC)) for p in ui_files()}
    assert {"pages/JLensPage.tsx", "hooks/useJLens.ts", "services/jlens.ts", "types/jlens.ts",
            "components/jlens/ReadoutPanel.tsx", "components/jlens/LensesPanel.tsx",
            "components/jlens/LensDetailDrawer.tsx", "components/jlens/OverrideBanner.tsx",
            "components/jlens/ImportLensDialog.tsx", "components/jlens/jlensText.ts"} <= rel
    assert not any("__tests__" in r or r.startswith("test/") for r in rel)
    assert all(p.is_file() and p.read_text(encoding="utf-8").strip() for p in ui_files())


def test_the_manual_pages_are_found():
    rel = {str(p.relative_to(MANUAL_DOCS)) for p in manual_pages()}
    assert {"features/jlens-lenses.md", "concepts/jlens.md"} <= rel
    assert all(p.is_file() for p in manual_pages())


def test_the_help_topic_is_found():
    topic = help_topic()
    assert "poised to say" in topic and "id: 'approvals'" not in topic


def test_the_answer_walk_reaches_routes_bodies_and_nested_models():
    texts = answer_descriptions()
    joined = "\n".join(texts.values())
    assert "What the model is poised to say at each layer and position" in joined  # an answer model's docstring
    assert "the claim set did not replicate at this scale" in joined  # a field of a model the answer names
    assert "Download from the Hugging Face Hub" in joined  # a request body's field
    assert any(where.startswith("POST /api/jlens/readout") for where in texts)  # the route's own text
    assert len(texts) > 50


# --- the audit ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", ui_files(), ids=lambda p: str(p.relative_to(UI_SRC)))
def test_no_causal_wording_in_the_ui(path):
    assert causal_words(path.read_text(encoding="utf-8")) == []


def test_no_causal_wording_in_the_help_topic():
    assert causal_words(help_topic()) == []


@pytest.mark.parametrize("path", manual_pages(), ids=lambda p: str(p.relative_to(MANUAL_DOCS)))
def test_no_causal_wording_in_the_manual(path):
    assert causal_words(path.read_text(encoding="utf-8")) == []


def test_no_causal_wording_in_the_answer_descriptions():
    hits = {where: causal_words(text) for where, text in answer_descriptions().items()}
    assert {where: h for where, h in hits.items() if h} == {}


# --- the handoff kind the copy names is the one the import accepts ----------------------------------------------

_KIND = re.compile(r"\b[a-z]+\.jlens-handoff/v\d+\b")


def test_every_handoff_kind_the_copy_names_is_the_one_accepted():
    """P9 finding: the import body's description, the manual page and the import dialog named
    `mistudio.jlens-handoff/v1` while the handoff mirror accepts only `miworkbench.jlens-handoff/v1` (a `Literal`), so an
    operator pasting the kind the UI showed was refused. Every kind any J-Lens copy names must be the accepted one."""
    from miserver.api.schemas.jlens_handoff import JLENS_HANDOFF_KIND

    texts = {str(p.relative_to(ROOT)): p.read_text(encoding="utf-8") for p in ui_files() + manual_pages()}
    texts.update(answer_descriptions())
    named = {where: set(_KIND.findall(text)) for where, text in texts.items()}
    assert any(JLENS_HANDOFF_KIND in kinds for kinds in named.values()), "no copy names the handoff kind: failing open"
    wrong = {where: kinds - {JLENS_HANDOFF_KIND} for where, kinds in named.items() if kinds - {JLENS_HANDOFF_KIND}}
    assert wrong == {}


# =================================================================================================================
# ENH-016 048 (task 6.9, FR-048.19, BR-020): the intervention-profile surfaces. A served intervention is steering:
# no profile surface calls it causal, validated or proven, or calls it evidence. The causal rule above already reads
# every J-Lens path; this adds the stricter words for the profile surfaces only: the panel, the drawer, the dialog
# and the hook (read whole), the `jlens-profiles` help topic, the manual page, the contract's v1.39 profile rows and
# subsection, and the live OpenAPI text of the `/api/jlens/profiles` routes.
#
# "evidence" is matched as a word of copy only: a code identifier (`profile.evidence`, `evidence:`, a test id
# `jlens-profile-evidence`) and a backtick span in markdown (the contract field `evidence`) are names, not copy.
# =================================================================================================================

PROFILE_UI_FILES: tuple[str, ...] = (
    "components/jlens/InterventionProfilesPanel.tsx",
    "components/jlens/ProfileDetailDrawer.tsx",
    "components/jlens/ActivateProfileDialog.tsx",
    "hooks/useJLensProfiles.ts",
    # the profile strings live here too (its "Intervention profiles" section); merge-head control N11b, 2026-12-10
    "components/jlens/jlensText.ts",
)
PROFILE_MANUAL_PAGE = MANUAL_DOCS / "features" / "jlens-intervention-profiles.md"
CONTRACT = ROOT / "docs" / "mcp-contract.md"
PROFILE_TOOLS = (
    "miserver_import_jlens_profile", "miserver_list_jlens_profiles", "miserver_get_jlens_profile",
    "miserver_activate_jlens_profile", "miserver_deactivate_jlens_profile", "miserver_delete_jlens_profile",
)
PROFILE_ROUTE_PREFIX = "/api/jlens/profiles"

#: BR-020's words for a served intervention, whole words, case-insensitive.
CLAIM = re.compile(r"\b(?:causes|controls|makes\s+the\s+model|causal|causally|proves|proven|validated)\b",
                   re.IGNORECASE)
EVIDENCE_WORD = re.compile(r"(?<![\w.'\"/-])evidence(?![\w'\":-])", re.IGNORECASE)
BACKTICKS = re.compile(r"`[^`\n]*`")


def profile_claims(text: str) -> list[str]:
    """Each forbidden phrase in profile copy, with a little context."""
    text = BACKTICKS.sub(" ", NOT_COPY.sub(" ", text))
    hits = list(CLAIM.finditer(text)) + list(EVIDENCE_WORD.finditer(text))
    return [text[max(0, m.start() - 40):m.end() + 40].replace("\n", " ") for m in hits]


def contract_profile_copy() -> str:
    """The v1.39 changelog entry, the six §4 rows, the profile subsection and the §5 v1.39 codes of
    `docs/mcp-contract.md` (the codes paragraph added after control N14 survived without it).

    The public mirror strips `docs/` but `docs/schemas/` (`sync-to-clean.yml`): there the contract's copy is audited
    by the private repository's CI only, so the callers skip loudly (review R048-8, as 047's R047-8)."""
    if not CONTRACT.exists():
        pytest.skip("docs/mcp-contract.md is not in this checkout (the public mirror strips docs/); the private "
                    "repository's CI audits it")
    text = CONTRACT.read_text(encoding="utf-8")
    start = text.index("**v1.39 (")
    # 048's entry only: it sits above 047's v1.38 entry since the rebase onto 047.
    parts = [text[start:min(i for i in (text.find("**v1.38 (", start), text.index("**v1.37 (", start)) if i > 0)]]
    parts += [line for line in text.splitlines() if line.startswith("| `miserver_") and
              line.split("|")[1].strip().split(" ")[0].strip("`") in PROFILE_TOOLS]
    sub = text.index("#### J-Lens intervention profiles (v1.39")
    parts.append(text[sub:text.index("\n### ", sub)])
    codes = text.index("**v1.39 codes (")
    parts.append(text[codes:text.index("\n\n", codes)])
    return "\n".join(parts)


@pytest.mark.parametrize("text", [
    "a causally validated swap", "this proves the direction", "Causal", "the evidence for this profile",
    "it controls the answer", "an edit that is proven"])
def test_the_profile_matcher_finds_claims(text):
    assert profile_claims(text)


@pytest.mark.parametrize("text", [
    "profile.evidence ?? {}", "evidence: Record<string, unknown>", 'data-testid="jlens-profile-evidence"',
    "`evidence` (miWorkbench's record)", "the validation class", "a matched control's", "rounded-control"])
def test_the_profile_matcher_skips_names(text):
    assert profile_claims(text) == []


def test_the_profile_sources_yield_their_text():
    for rel in PROFILE_UI_FILES:
        assert (UI_SRC / rel).read_text(encoding="utf-8").strip(), rel
    assert "Intervention profiles" in (UI_SRC / PROFILE_UI_FILES[0]).read_text(encoding="utf-8")
    assert "From miWorkbench" in (UI_SRC / PROFILE_UI_FILES[1]).read_text(encoding="utf-8")
    assert "authored value" in PROFILE_MANUAL_PAGE.read_text(encoding="utf-8")
    assert "authored value" in help_topic("jlens-profiles")
    copy = contract_profile_copy()
    for tool in PROFILE_TOOLS:
        assert tool in copy, tool
    assert "coordinate_swap" in copy and "JLENS_LAYER_CONTENTION" in copy
    assert "v1.39 codes" in copy and "JLENS_SWAP_DIRECTIONS_TOO_SIMILAR` (422" in copy


#: 047's watchlist block of `jlensText.ts` (its own honesty lines say "not evidence", which 047's audit owns).
WATCH_BLOCK = ("// --- 047: watchlists", "// --- Intervention profiles")


def profile_ui_text(rel: str) -> str:
    """A profile UI file's text, without 047's watchlist block when the file is the shared copy module."""
    text = (UI_SRC / rel).read_text(encoding="utf-8")
    start, stop = text.find(WATCH_BLOCK[0]), text.find(WATCH_BLOCK[1])
    if 0 <= start < stop:
        text = text[:start] + text[stop:]
    return text


def test_only_the_watch_block_is_cut():
    text = profile_ui_text("components/jlens/jlensText.ts")
    assert WATCH_BLOCK[0] not in text and WATCH_BLOCK[1] in text and "JLENS_LAYER_CONTENTION" in text


@pytest.mark.parametrize("rel", PROFILE_UI_FILES)
def test_no_claim_in_the_profile_ui(rel):
    assert profile_claims(profile_ui_text(rel)) == []


def test_no_claim_in_the_profile_help_topic():
    assert profile_claims(help_topic("jlens-profiles")) == []


def test_no_claim_in_the_profile_manual_page():
    assert profile_claims(PROFILE_MANUAL_PAGE.read_text(encoding="utf-8")) == []


def test_no_claim_in_the_contract_profile_rows():
    assert profile_claims(contract_profile_copy()) == []


def test_no_claim_in_the_profile_route_answers():
    texts = {w: t for w, t in answer_descriptions().items() if PROFILE_ROUTE_PREFIX in w.split(".")[0]}
    assert len({w.split(".")[0] for w in texts}) >= 6, "the profile routes yield no OpenAPI text: failing open"
    hits = {where: profile_claims(text) for where, text in texts.items()}
    assert {where: h for where, h in hits.items() if h} == {}
