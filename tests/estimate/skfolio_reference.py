# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Results of skfolio 1.17.11 that ``test_estimate_comovement.py`` compares with.

Stored as numbers, so that the tests don't need skfolio and its dependencies. They hold for the
returns made by ``_returns`` in that file. To compute them again, run
``uv run --group test --with skfolio==1.17.11 python`` in ``tests/estimate`` and call::

    from skfolio.moments import DetoneCovariance, EmpiricalCovariance, GerberCovariance
    from test_estimate_comovement import _correlation_of, _returns

    sample = EmpiricalCovariance(nearest=False)
    DetoneCovariance(covariance_estimator=sample, n_markets=1, nearest=False).fit(_returns()).covariance_
    _correlation_of(GerberCovariance(threshold=0.5, nearest=False).fit(_returns(t=120)).covariance_)

Each matrix is symmetric and stored as the rows of its lower triangle.
"""

import numpy as np

#: The detoned covariance, by the number of components removed.
_DETONED: dict[int, list[list[float]]] = {
    1: [
        [0.00020788978462590697],
        [-8.053256194755409e-05, 0.00037538876158639713],
        [-6.513275046549998e-05, -7.43718130739213e-05, 0.0005552581017521177],
        [-6.112836653778828e-05, -0.00014754439294105247, -0.00018159692338122282, 0.0009736274402598712],
        [
            -0.00014353890786753307,
            -7.911782071767726e-05,
            -0.00017267301745348883,
            -0.00014984719675770813,
            0.001282317105922621,
        ],
        [
            -6.74564528802749e-05,
            -0.00014762478407029763,
            -0.0001876455696817327,
            -0.0002896118148517661,
            -0.0003591116538066803,
            0.0015682786542401037,
        ],
    ],
    2: [
        [0.00020788978462590697],
        [0.0001419721315795769, 0.00037538876158639713],
        [-1.762038571650505e-05, -0.00017653280453858996, 0.0005552581017521177],
        [-0.0002160832993433533, -0.00010512571132914159, -0.00016146311405172546, 0.0009736274402598712],
        [
            6.150575475202101e-05,
            -0.00038301713801515945,
            -0.0002746840775701639,
            -7.497277690951097e-05,
            0.001282317105922621,
        ],
        [
            -0.0003382742405001382,
            -2.1013628728050868e-05,
            -0.00014564903739369204,
            -0.0003670338458027073,
            -0.0002269234155605548,
            0.0015682786542401037,
        ],
    ],
}

#: The correlation of the Gerber covariance, by threshold.
_GERBER: dict[float, list[list[float]]] = {
    0.3: [
        [1.0],
        [0.32456140350877194, 1.0],
        [0.46491228070175444, 0.32758620689655166, 1.0],
        [0.3571428571428572, 0.29464285714285715, 0.33620689655172414, 1.0],
        [0.35344827586206895, 0.25, 0.3620689655172414, 0.2782608695652174, 1.0],
        [0.3389830508474576, 0.2894736842105263, 0.33035714285714285, 0.30357142857142855, 0.29464285714285715, 1.0],
    ],
    0.5: [
        [1.0],
        [0.3786407766990291, 1.0],
        [0.34, 0.3018867924528301, 1.0],
        [0.26732673267326734, 0.23076923076923075, 0.22641509433962262, 1.0],
        [0.29411764705882354, 0.29292929292929293, 0.3267326732673268, 0.3, 1.0],
        [0.3168316831683169, 0.28431372549019607, 0.32323232323232326, 0.27, 0.29591836734693877, 1.0],
    ],
    0.9: [
        [1.0],
        [0.2923076923076923, 1.0],
        [0.21875000000000003, 0.20547945205479448, 1.0],
        [0.2456140350877193, 0.24285714285714283, 0.15384615384615383, 1.0],
        [0.296875, 0.2638888888888889, 0.22535211267605637, 0.2923076923076923, 1.0],
        [0.25396825396825395, 0.2318840579710145, 0.22727272727272727, 0.19999999999999998, 0.2647058823529412, 1.0],
    ],
}


def _symmetric(rows: list[list[float]]) -> np.ndarray:
    """The full matrix from the rows of its lower triangle."""
    matrix = np.zeros((len(rows), len(rows)))
    for i, row in enumerate(rows):
        matrix[i, : i + 1] = matrix[: i + 1, i] = row
    return matrix


def detoned_covariance(components: int) -> np.ndarray:
    """Return skfolio's detoned covariance of ``_returns()`` with ``components`` removed."""
    return _symmetric(_DETONED[components])


def gerber_correlation(threshold: float) -> np.ndarray:
    """Return skfolio's Gerber correlation of ``_returns(t=120)`` at ``threshold``."""
    return _symmetric(_GERBER[threshold])
