"""
SAE weight loading.

Loads SAE weights from SafeTensors or NPZ files.
"""

import hashlib
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from safetensors.torch import load_file

from miserver.ml.sae_config import SAEConfig
from miserver.ml.sae_encode import (
    THRESHOLD_KEYS,
    EncodeParams,
    SaeEncodeUnsupported,
    check_encodable,
)
from miserver.ml.sae_wrapper import LoadedSAE

logger = logging.getLogger(__name__)


def _file_sha256(path: Path) -> str:
    """sha256 (lowercase hex) of one file, read in 1 MiB blocks: the value miWorkbench writes as a definition's
    `weights_sha256` for the same weights file (ENH-011 X-2)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


#: Encoder / decoder weight keys, by what their key says about orientation (049 FTID section 5).
W_ENC_KEYS = ("W_enc", "encoder.weight", "W_e", "w_enc", "W")  # "W": a bare key, orientation unknown
W_DEC_KEYS = ("W_dec", "decoder.weight", "W_d", "w_dec")
SAELENS_KEYS = frozenset({"W_enc", "W_dec"})
LINEAR_KEYS = frozenset({"encoder.weight", "decoder.weight"})


class SAELoader:
    """
    Loads SAE weights from disk.

    Supports:
    - SAELens SafeTensors format with cfg.json config
    - Gemma-Scope NPZ format (config inferred from array shapes)

    Usage:
        loader = SAELoader()
        config = loader.load_config("/path/to/sae")
        sae = loader.load("/path/to/sae", device="cuda")
    """

    def load_config(self, cache_path: str | Path) -> SAEConfig:
        """
        Load SAE configuration from cache path.

        Tries to load from cfg.json first, then falls back to inferring
        from NPZ file if no config file is found.

        Args:
            cache_path: Path to SAE directory.

        Returns:
            Parsed SAEConfig.
        """
        path = Path(cache_path)

        # Try loading from cfg.json first
        try:
            return SAEConfig.from_json(cache_path)
        except FileNotFoundError:
            pass

        # Fall back to inferring config from npz file
        npz_path = self._find_npz_file(path)
        if npz_path:
            logger.info(f"No cfg.json found, inferring config from {npz_path}")
            return SAEConfig.from_npz(npz_path, dir_path=path)

        # No config source found
        raise FileNotFoundError(
            f"No configuration source found in {path}. "
            f"Expected cfg.json or params.npz file."
        )

    def _find_npz_file(self, path: Path) -> Path | None:
        """Find NPZ weights file in directory."""
        if not path.is_dir():
            return None

        # Check common names
        common_names = ["params.npz", "weights.npz", "sae.npz"]
        for name in common_names:
            npz_path = path / name
            if npz_path.exists():
                return npz_path

        # Look for any .npz file
        npz_files = list(path.glob("*.npz"))
        if npz_files:
            return npz_files[0]

        return None

    def load(
        self,
        cache_path: str | Path,
        device: str = "cpu",
        dtype: Optional[torch.dtype] = None,
    ) -> LoadedSAE:
        """
        Load SAE weights and create wrapper.

        Supports both SafeTensors (.safetensors) and NPZ (.npz) formats.

        Args:
            cache_path: Path to downloaded SAE directory.
            device: Target device (cuda/cpu).
            dtype: Override weight dtype (None = use config dtype).

        Returns:
            LoadedSAE wrapper ready for use.

        Raises:
            FileNotFoundError: If config or weights file not found.
            KeyError: If required weight tensors not found.
        """
        path = Path(cache_path)

        # Load config
        config = self.load_config(cache_path)

        # Try to find weights file (safetensors or npz)
        weights_path = self._find_weights_file(path)

        logger.info(f"Loading SAE from {weights_path}")

        # Load weights based on file type
        if weights_path.suffix == ".npz":
            tensors = self._load_npz_weights(weights_path)
        else:
            tensors = self._load_safetensors_weights(weights_path)

        # The encode rule, checked BEFORE anything is built (FR-049.2): a cfg miServer cannot encode
        # refuses here, so no path ever serves it under a guessed rule.
        encode_params = check_encodable(
            config, frozenset(tensors["names"]), from_npz_only=weights_path.suffix == ".npz"
        )

        # Convert dtype if specified
        target_dtype = dtype or self._str_to_dtype(config.dtype)

        W_enc = tensors["W_enc"].to(target_dtype)
        b_enc = tensors["b_enc"].to(target_dtype)
        W_dec = tensors["W_dec"].to(target_dtype)
        b_dec = tensors["b_dec"].to(target_dtype)
        threshold = tensors.get("threshold")
        if threshold is not None:
            threshold = threshold.to(target_dtype).reshape(-1)
            if threshold.numel() == 1:  # BatchTopK's scalar threshold, broadcast (049 FTID T10)
                threshold = threshold.expand(config.d_sae).contiguous()

        # Validate and, if necessary, re-orient weights (by KEY first, FR-049.10)
        W_enc, b_enc, W_dec, b_dec = self._validate_shapes(
            W_enc, b_enc, W_dec, b_dec, config,
            w_enc_key=tensors["W_enc_key"], w_dec_key=tensors["W_dec_key"],
        )
        if threshold is not None and threshold.shape != (config.d_sae,):
            raise ValueError(
                f"threshold shape mismatch: expected ({config.d_sae},), got {tuple(threshold.shape)}")

        # Create wrapper
        loaded_sae = LoadedSAE(
            W_enc=W_enc,
            b_enc=b_enc,
            W_dec=W_dec,
            b_dec=b_dec,
            config=config,
            device=device,
            # ENH-011 X-2: the attached side of the bind's weights comparison, from the file read above.
            weights_sha256=_file_sha256(weights_path),
            encode_params=encode_params,
            gate_threshold=threshold if encode_params.activation == "jumprelu" else None,
        )

        logger.info(
            f"Loaded SAE: d_in={config.d_in}, d_sae={config.d_sae}, "
            f"memory={loaded_sae.estimate_memory_mb():.1f}MB, device={device}"
        )

        return loaded_sae

    def _load_safetensors_weights(self, weights_path: Path) -> dict:
        """Load weights from SafeTensors file: the four tensors, their keys, and any threshold."""
        state_dict = load_file(weights_path)
        return self._pick_tensors(state_dict)

    def _load_npz_weights(self, weights_path: Path) -> dict:
        """Load weights from NPZ file (Gemma-Scope format), including its JumpReLU `threshold`."""
        data = np.load(weights_path)
        state = {key: torch.from_numpy(data[key].copy()) for key in data.files}
        return self._pick_tensors(state)

    def _pick_tensors(self, state_dict: dict) -> dict:
        w_enc_key, W_enc = self._get_tensor(state_dict, list(W_ENC_KEYS))
        _, b_enc = self._get_tensor(state_dict, ["b_enc", "encoder.bias", "b_e", "bias_enc"])
        w_dec_key, W_dec = self._get_tensor(state_dict, list(W_DEC_KEYS))
        _, b_dec = self._get_tensor(state_dict, ["b_dec", "decoder.bias", "b_d", "bias_dec"])
        threshold = None
        for key in THRESHOLD_KEYS:
            if key in state_dict:
                threshold = state_dict[key]
                break
        return {
            "W_enc": W_enc, "b_enc": b_enc, "W_dec": W_dec, "b_dec": b_dec,
            "threshold": threshold, "W_enc_key": w_enc_key, "W_dec_key": w_dec_key,
            "names": tuple(state_dict.keys()),
        }

    def tensor_names(self, weights_path: Path) -> frozenset[str]:
        """The keys of a weights file, without reading its tensors."""
        if weights_path.suffix == ".npz":
            with np.load(weights_path) as data:
                return frozenset(data.files)
        from safetensors import safe_open

        with safe_open(str(weights_path), framework="pt") as handle:
            return frozenset(handle.keys())

    def encode_params_for(self, cache_path: str | Path, *,
                          path_kind: str = "full_width") -> EncodeParams:
        """The SAE's encode params from its cfg and its weight-file keys, or `SaeEncodeUnsupported`.

        Reads no tensor: the download-completion and compatibility checks run it before any load.
        """
        path = Path(cache_path)
        config = self.load_config(path)
        weights_path = self._find_weights_file(path)
        return check_encodable(
            config, self.tensor_names(weights_path),
            from_npz_only=weights_path.suffix == ".npz", path_kind=path_kind,  # type: ignore[arg-type]
        )

    def _find_weights_file(self, path: Path) -> Path:
        """
        Find SAE weights file in directory.

        Supports both SafeTensors (.safetensors) and NPZ (.npz) formats.

        Args:
            path: Directory to search.

        Returns:
            Path to weights file.

        Raises:
            FileNotFoundError: If no weights file found.
        """
        # Check common safetensors names first
        safetensors_names = [
            "sae_weights.safetensors",
            "model.safetensors",
            "weights.safetensors",
            "sae.safetensors",
        ]

        for name in safetensors_names:
            weights_path = path / name
            if weights_path.exists():
                return weights_path

        # Look for any .safetensors file
        safetensors_files = list(path.glob("*.safetensors"))
        if safetensors_files:
            # Prefer files with "sae" or "weight" in name
            for f in safetensors_files:
                if "sae" in f.name.lower() or "weight" in f.name.lower():
                    return f
            return safetensors_files[0]

        # Check common npz names (Gemma-Scope format)
        npz_names = ["params.npz", "weights.npz", "sae.npz"]

        for name in npz_names:
            weights_path = path / name
            if weights_path.exists():
                return weights_path

        # Look for any .npz file
        npz_files = list(path.glob("*.npz"))
        if npz_files:
            return npz_files[0]

        raise FileNotFoundError(
            f"No weights file found in {path}. "
            f"Expected .safetensors or .npz file (e.g., sae_weights.safetensors, params.npz)."
        )

    def _get_tensor(self, state_dict: dict, names: list[str]) -> tuple[str, torch.Tensor]:
        """
        Get tensor from state dict, trying multiple names.

        Args:
            state_dict: Loaded state dictionary.
            names: List of possible tensor names to try.

        Returns:
            (the key it was found under, the tensor). The key fixes its orientation (FR-049.10).

        Raises:
            KeyError: If tensor not found under any name.
        """
        for name in names:
            if name in state_dict:
                return name, state_dict[name]

        raise KeyError(
            f"Could not find tensor. Tried: {names}. "
            f"Available keys: {list(state_dict.keys())}"
        )

    def _validate_shapes(
        self,
        W_enc: torch.Tensor,
        b_enc: torch.Tensor,
        W_dec: torch.Tensor,
        b_dec: torch.Tensor,
        config: SAEConfig,
        w_enc_key: str = "W_enc",
        w_dec_key: str = "W_dec",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Validate weight tensor shapes against config and auto-correct transposed weights.

        Some SAE checkpoints store weights in the transposed orientation.  Rather
        than logging a warning and proceeding with wrong-shaped tensors (which
        silently corrupts every matrix multiply), we transpose automatically and
        log an INFO message so the correction is visible in the logs.

        Returns:
            Tuple of (W_enc, b_enc, W_dec, b_dec) with any transpositions applied.

        Raises:
            ValueError: If shapes are irrecoverably wrong.
        """
        # ORIENTATION BY KEY FIRST (FR-049.10, 049 FTID section 5). A square SAE (d_in == d_sae) has
        # no shape signal, so before 049 an `nn.Linear` file was used untransposed and every feature
        # read another feature's row. `nn.Linear` keys are (out, in): always transposed. SAELens keys
        # are (d_in, d_sae) / (d_sae, d_in). Any other key on a square file is a guess: refuse.
        square = config.d_in == config.d_sae
        if w_enc_key in LINEAR_KEYS:
            W_enc = W_enc.T.contiguous()
        elif square and w_enc_key not in SAELENS_KEYS:
            raise SaeEncodeUnsupported("orientation_ambiguous", field="weights", value=w_enc_key)
        if w_dec_key in LINEAR_KEYS:
            W_dec = W_dec.T.contiguous()
        elif square and w_dec_key not in SAELENS_KEYS:
            raise SaeEncodeUnsupported("orientation_ambiguous", field="weights", value=w_dec_key)

        # W_enc should be (d_in, d_sae)
        if W_enc.shape != (config.d_in, config.d_sae):
            if W_enc.shape == (config.d_sae, config.d_in):
                logger.info(
                    "sae_loader_transposed_W_enc_auto_corrected: %s -> %s",
                    tuple(W_enc.shape),
                    (config.d_in, config.d_sae),
                )
                W_enc = W_enc.T.contiguous()
            else:
                raise ValueError(
                    f"W_enc shape mismatch: expected ({config.d_in}, {config.d_sae}), "
                    f"got {tuple(W_enc.shape)}"
                )

        # b_enc should be (d_sae,)
        if b_enc.shape[0] != config.d_sae or b_enc.dim() != 1:
            raise ValueError(
                f"b_enc shape mismatch: expected ({config.d_sae},), "
                f"got {tuple(b_enc.shape)}"
            )

        # W_dec should be (d_sae, d_in)
        if W_dec.shape != (config.d_sae, config.d_in):
            if W_dec.shape == (config.d_in, config.d_sae):
                logger.info(
                    "sae_loader_transposed_W_dec_auto_corrected: %s -> %s",
                    tuple(W_dec.shape),
                    (config.d_sae, config.d_in),
                )
                W_dec = W_dec.T.contiguous()
            else:
                raise ValueError(
                    f"W_dec shape mismatch: expected ({config.d_sae}, {config.d_in}), "
                    f"got {tuple(W_dec.shape)}"
                )

        # b_dec should be (d_in,)
        if b_dec.shape[0] != config.d_in or b_dec.dim() != 1:
            raise ValueError(
                f"b_dec shape mismatch: expected ({config.d_in},), "
                f"got {tuple(b_dec.shape)}"
            )

        return W_enc, b_enc, W_dec, b_dec

    def _str_to_dtype(self, dtype_str: str) -> torch.dtype:
        """
        Convert string dtype to torch dtype.

        Args:
            dtype_str: String dtype (e.g., "float32", "fp16").

        Returns:
            Corresponding torch.dtype.
        """
        mapping = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float64": torch.float64,
            "fp64": torch.float64,
        }
        return mapping.get(dtype_str.lower(), torch.float32)
