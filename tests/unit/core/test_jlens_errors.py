"""ENH-016 046 task 1.4 (IC-046-4): the J-Lens refusals answer real HTTP statuses (400 input, 404 missing, 409
state, 422 untrusted or invalid file), never the circuit-era envelope 200, and every one is client-safe (its message
is composed by miServer). The `/v1` map rows are held by `tests/unit/api/test_error_map_complete.py`."""

from __future__ import annotations

import pytest

from miserver.core import errors

EXPECTED = {
    "JLensNotFoundError": ("JLENS_NOT_FOUND", 404),
    "JLensPathOutsideRootError": ("JLENS_PATH_OUTSIDE_ROOT", 400),
    "JLensUnsafeFileError": ("JLENS_UNSAFE_FILE", 422),
    "JLensSha256MismatchError": ("JLENS_SHA256_MISMATCH", 422),
    "JLensValidationFailedError": ("JLENS_VALIDATION_FAILED", 422),
    "JLensRecipeUnsupportedError": ("JLENS_RECIPE_UNSUPPORTED", 422),
    "JLensIdentityMismatchError": ("JLENS_IDENTITY_MISMATCH", 409),
    "JLensNotBaseWeightsError": ("JLENS_NOT_BASE_WEIGHTS", 409),
    "JLensUngatedError": ("JLENS_UNGATED", 409),
    "JLensNoGoError": ("JLENS_NO_GO", 409),
    "JLensEngineUnsupportedError": ("JLENS_ENGINE_UNSUPPORTED", 400),
    "JLensNotMountedError": ("JLENS_NOT_MOUNTED", 409),
    "JLensInUseError": ("JLENS_IN_USE", 409),
    "JLensLensStaleError": ("JLENS_LENS_STALE", 409),
    "JLensOverrideNotNeededError": ("JLENS_OVERRIDE_NOT_NEEDED", 409),
    "JLensOverrideNotFoundError": ("JLENS_OVERRIDE_NOT_FOUND", 404),
    "JLensLayerNotFittedError": ("JLENS_LAYER_NOT_FITTED", 400),
    "JLensFinalNormUnresolvedError": ("JLENS_FINAL_NORM_UNRESOLVED", 409),
    "JLensImportSourceError": ("JLENS_IMPORT_SOURCE", 400),
    "JLensReadoutInputError": ("JLENS_READOUT_INPUT", 400),
    # 047 (FR-047.2, FR-047.3)
    "WatchlistUnscorableError": ("WATCHLIST_UNSCORABLE", 422),
    "WatchlistDefinitionUnknownError": ("WATCHLIST_DEFINITION_UNKNOWN", 422),
    "WatchlistNotFoundError": ("WATCHLIST_NOT_FOUND", 404),
    "WatchEventNotFoundError": ("WATCH_EVENT_NOT_FOUND", 404),
    "WatchlistConflictError": ("WATCHLIST_CONFLICT", 409),
    "WatchlistOverBudgetError": ("WATCHLIST_OVER_BUDGET", 409),
    "WatchlistParityFailedError": ("WATCHLIST_PARITY_FAILED", 409),
    "JLensLayerContentionError": ("JLENS_LAYER_CONTENTION", 409),
    "JLensProfileNotFoundError": ("JLENS_PROFILE_NOT_FOUND", 404),
    "JLensPrimitiveUnsupportedError": ("JLENS_PRIMITIVE_UNSUPPORTED", 422),
    "JLensDirectionBasisUnsupportedError": ("JLENS_DIRECTION_BASIS_UNSUPPORTED", 422),
    "JLensDirectionMismatchError": ("JLENS_DIRECTION_MISMATCH", 422),
    "JLensSwapDirectionsTooSimilarError": ("JLENS_SWAP_DIRECTIONS_TOO_SIMILAR", 422),
    "JLensLayerBudgetError": ("JLENS_LAYER_BUDGET", 422),
    "JLensHubIndexInvalidError": ("JLENS_HUB_INDEX_INVALID", 422),
    "JLensWriteScopeUnsupportedError": ("JLENS_WRITE_SCOPE_UNSUPPORTED", 422),
    "JLensProfileActiveError": ("JLENS_PROFILE_ACTIVE", 409),
    "JLensHubLensNotHeldError": ("JLENS_HUB_LENS_NOT_HELD", 409),
}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_each_class_has_its_code_and_real_status(name):
    cls = getattr(errors, name)
    assert (cls.code, cls.status_code) == EXPECTED[name]
    assert cls.message_is_client_safe is True


def test_the_set_is_exactly_the_jlens_subclasses():
    found = {c.__name__ for c in errors.JLensError.__subclasses__()}
    assert found == set(EXPECTED)
