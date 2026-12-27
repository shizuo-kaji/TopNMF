"""Shared data and model configuration for the Hangul notebook and video."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from TopNMF import (
    CubicalComplex,
    DirectFiltration,
    OptimizationConfig,
    PersistenceRegularizer,
    TopologicalNMF,
    total_squared_persistence,
)


HANGUL_LABELS = ("가", "다", "라", "갸", "댜", "랴")
HANGUL_SHAPE = (64, 64)
HANGUL_JAMO = ("g", "d", "l", "a", "ya")
HANGUL_SPLIT_COLUMN = 41
HANGUL_INIT = "nndsvda"
HANGUL_MAX_ITER = 5000


def load_hangul_images(font_path: str | Path) -> np.ndarray:
    """Render the six binary glyphs used by the published notebook example.

    Parameters
    ----------
    font_path : str or pathlib.Path
        Path to ``NanumGothicCoding-Regular.ttf``.

    Returns
    -------
    np.ndarray
        Float32 images with shape ``(6, 64, 64)`` and values zero or one.

    Notes
    -----
    The 48-point font, placement, and strict 0.5 threshold intentionally
    preserve the original notebook pixels, including the font's bearings.
    """
    path = Path(font_path)
    if not path.is_file():
        raise FileNotFoundError(f"Required local font is missing: {path}")
    font = ImageFont.truetype(str(path), 48)
    images = []
    for label in HANGUL_LABELS:
        image = Image.new("L", HANGUL_SHAPE, color=0)
        draw = ImageDraw.Draw(image)
        box = draw.textbbox((0, 0), label, font=font)
        width, height = box[2] - box[0], box[3] - box[1]
        draw.text(
            ((HANGUL_SHAPE[0] - width) / 2, (HANGUL_SHAPE[1] - height) / 2),
            label,
            fill=255,
            font=font,
        )
        images.append(np.asarray(image, dtype=np.float32) / 255.0)
    return (np.stack(images) > 0.5).astype(np.float32)


def segment_hangul_atoms(images: np.ndarray) -> np.ndarray:
    """Extract and verify the five reusable consonant and vowel images.

    Parameters
    ----------
    images : np.ndarray
        The six images from :func:`load_hangul_images`, in their original order.

    Returns
    -------
    np.ndarray
        Five image atoms of shape ``(5, 64, 64)`` ordered as ``HANGUL_JAMO``.

    Raises
    ------
    ValueError
        The images do not reproduce exactly from the expected five parts.
    """
    values = np.asarray(images)
    if values.shape != (len(HANGUL_LABELS), *HANGUL_SHAPE):
        raise ValueError("Hangul images must have shape (6, 64, 64)")
    left = values.copy()
    right = values.copy()
    left[:, :, HANGUL_SPLIT_COLUMN:] = 0.0
    right[:, :, :HANGUL_SPLIT_COLUMN] = 0.0
    atoms = np.stack([left[0], left[1], left[2], right[0], right[3]])
    coefficients = np.zeros((len(values), len(atoms)), dtype=values.dtype)
    for index in range(len(values)):
        coefficients[index, index % 3] = 1.0
        coefficients[index, 3 if index < 3 else 4] = 1.0
    reconstructed = coefficients @ atoms.reshape(len(atoms), -1)
    if not np.array_equal(values.reshape(len(values), -1), reconstructed):
        raise ValueError("The Hangul glyphs do not decompose into the five expected jamo")
    return atoms


def make_hangul_model(
    random_state: int = 0,
    max_iter: int = HANGUL_MAX_ITER,
    *,
    learning_rate: float = 5e-3,
) -> TopologicalNMF:
    """Construct the notebook's deterministic connected-support NMF model.

    Parameters
    ----------
    random_state : int, default=0
        Seed passed to the estimator. NNDSVDa initialization is deterministic.
    max_iter : int, default=5000
        Number of projected Adam updates; early stopping is disabled.
    learning_rate : float, default=0.005
        Adam step size. A smaller value can refine explicitly supplied factors.

    Returns
    -------
    TopologicalNMF
        Unfitted rank-five model with the original Hangul experiment settings.
    """
    filtration = DirectFiltration(
        CubicalComplex(superlevel=True, mode="V", max_dimension=0),
        shape=HANGUL_SHAPE,
    )
    return TopologicalNMF(
        5,
        regularizers=[
            PersistenceRegularizer(
                filtration,
                lambda diagrams: total_squared_persistence(diagrams, (0,)),
                weight=0.1,
                reduction="mean",
                name="connected_support",
            ),
        ],
        optimization=OptimizationConfig(
            max_iter=max_iter,
            learning_rate=learning_rate,
            init=HANGUL_INIT,
            patience=0,
            basis_constraint="unit_max",
        ),
        random_state=random_state,
    )
