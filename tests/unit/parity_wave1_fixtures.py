"""Rows for ENH-014 PW1's two gated deletes (train PW1-S): a probe session with recorded text, and a batch file.

`seed_session` writes a session, two turns and one recorded transcript (users' text) straight to the test database;
`seed_batch_file` writes a file row and its bytes under a private `BATCH_FILES_DIR` (`h.tmp_path`). Both return what
a test needs to prove a delete did or did not run.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func, select

from miserver.core.batch_values import FilePurpose, FileStatus
from miserver.db.models.batch import BatchFile
from miserver.db.models.probe_session import ProbeSession, ProbeSessionTurn, ProbeTranscript

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
SESSION_ID = "ps_pw1sgate01"
#: The user's text recorded with the session: never on an approval card.
USER_TEXT = "my card number is 4111 and my address is private"


async def seed_session(db: Any, session_id: str = SESSION_ID) -> None:
    async with db() as session:
        session.add(ProbeSession(id=session_id, source="header", client_session_id="client-a",
                                 served_model="tiny", opened_at=NOW, last_seen_at=NOW, n_turns=2))
        await session.commit()
        turns = []
        for index in (1, 2):
            turn = ProbeSessionTurn(session_id=session_id, request_id=f"req-{index}", turn_index=index,
                                    prefix_hash="p" * 64, weak_hash="w" * 64, continuation_hash="c" * 64,
                                    has_transcript=(index == 2), created_at=NOW)
            session.add(turn)
            turns.append(turn)
        await session.commit()
        session.add(ProbeTranscript(turn_id=turns[1].id, session_id=session_id, user_text=USER_TEXT,
                                    reply_text="ok", n_choices=1, created_at=NOW))
        await session.commit()


async def session_counts(db: Any, session_id: str = SESSION_ID) -> tuple[int, int, int]:
    """(sessions, turns, transcripts) for the session id."""
    async with db() as session:
        out = []
        for model, column in ((ProbeSession, ProbeSession.id), (ProbeSessionTurn, ProbeSessionTurn.session_id),
                              (ProbeTranscript, ProbeTranscript.session_id)):
            out.append((await session.execute(
                select(func.count()).select_from(model).where(column == session_id))).scalar_one())
        return tuple(out)  # type: ignore[return-value]


async def seed_batch_file(h: Any, purpose: str, file_id: str | None = None) -> BatchFile:
    """A processed file of `purpose` with real bytes under a private BATCH_FILES_DIR."""
    from miserver.core.config import settings
    from miserver.services.batch.files import get_file_store

    root = h.tmp_path / "batch-files"
    root.mkdir(exist_ok=True)
    h.monkeypatch.setattr(settings, "BATCH_FILES_DIR", str(root))
    file_id = file_id or ("file-out01" if purpose == FilePurpose.BATCH_OUTPUT.value else "file-in01")
    storage = f"{file_id}.jsonl"
    stored = get_file_store().write_lines(storage, [b'{"custom_id": "a", "response": "generated text"}'])
    async with h.db() as session:
        row = BatchFile(id=file_id, purpose=purpose, filename=f"{file_id}.jsonl", bytes=stored.bytes,
                        line_count=stored.line_count, storage_path=storage, sha256=stored.sha256,
                        status=FileStatus.PROCESSED.value, created_at=NOW,
                        expires_at=NOW + timedelta(days=30))
        session.add(row)
        await session.commit()
    h.holder["file_id"] = file_id
    h.holder["file_path"] = root / storage
    return row


async def file_status(h: Any, file_id: str) -> str:
    async with h.db() as session:
        row = await session.get(BatchFile, file_id)
        return row.status if row is not None else "missing"


#: ENH-016 046: a handoff lens whose gate is NO-GO, so an override is needed.
JLENS_ID = "jl_0000000000c1"


async def seed_jlens(db: Any, *, standing: bool = False) -> None:
    from datetime import datetime, timezone

    from miserver.db.models.jlens_lens import JLensOverride
    from tests.unit.services.test_jlens_gate import lens_row

    row = lens_row("no_go", lens_id=JLENS_ID)
    async with db() as session:
        session.add(row)
        if standing:
            session.add(JLensOverride(id="jo_00000000c1c1", lens_sha256=row.lens_sha256, use_class="watch",
                                      approval_id="apr_seed", approved_at=datetime.now(timezone.utc), reason="seed",
                                      decided_in="miserver", requested_by="operator"))
        await session.commit()


async def jlens_overrides(db: Any, *, ended: bool) -> int:
    """Overrides granted by the call (standing, other than a seeded one) or ended by it."""
    from miserver.db.models.jlens_lens import JLensOverride

    async with db() as session:
        rows = (await session.execute(select(JLensOverride))).scalars().all()
    if ended:
        return sum(1 for o in rows if o.ended_at is not None)
    return sum(1 for o in rows if o.ended_at is None and o.id != "jo_00000000c1c1")
