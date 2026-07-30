"""M1 tests: constructed 10-10 geometry and Perrin spherical splines."""

from __future__ import annotations

import numpy as np
import pytest

from eegkit import montage as M

CH19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
        "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]


def test_landmarks_sit_where_the_geometry_says():
    # Cz at the vertex, Fpz anterior, Oz posterior, T7/T8 symmetric laterals.
    assert np.allclose(M.lookup("Cz"), [0, 0, 1], atol=1e-9)
    assert M.lookup("Fpz")[1] > 0.9 and M.lookup("Oz")[1] < -0.9
    assert np.allclose(M.lookup("T7") * [-1, 1, 1], M.lookup("T8"), atol=1e-9)


def test_every_position_is_on_the_unit_sphere():
    for label in M._STANDARD:
        assert np.isclose(np.linalg.norm(M.lookup(label)), 1.0, atol=1e-9), label


def test_lookup_is_case_insensitive_and_resolves_aliases():
    assert np.allclose(M.lookup("t3"), M.lookup("T7"))
    assert np.allclose(M.lookup("T5"), M.lookup("P7"))
    assert np.allclose(M.lookup("M1"), M.lookup("TP9"))
    assert M.lookup("NotAnElectrode") is None


def test_standard_montage_is_lenient_but_strict_on_request():
    montage = M.standard_montage(CH19 + ["ECG"])
    assert montage.missing(CH19 + ["ECG"]) == ["ECG"]
    with pytest.raises(KeyError, match="not in the built-in"):
        M.standard_montage(["ECG"], strict=True)


def test_coords_raises_naming_the_unplaceable_channel():
    montage = M.standard_montage(CH19)
    with pytest.raises(KeyError, match="ECG"):
        montage.coords(CH19 + ["ECG"])


def test_neighbours_are_anatomically_sensible():
    near = M.standard_montage(CH19).neighbours(CH19, k=4)
    assert set(near["C3"]) == {"Cz", "F3", "P3", "T7"}
    assert "O2" in near["O1"]


def test_custom_position_file_supports_an_unknown_cap(tmp_path):
    path = tmp_path / "cap.csv"
    path.write_text("label,x,y,z\nAAA,1,0,0\nBBB,0,1,0\nCCC,0,0,1\n")
    montage = M.read_positions(path)
    assert set(montage.positions) == {"AAA", "BBB", "CCC"}
    assert np.allclose(montage.positions["CCC"], [0, 0, 1])


def test_theta_phi_positions_are_accepted(tmp_path):
    path = tmp_path / "cap.csv"
    path.write_text("label,theta,phi\nTOP,0,0\nSIDE,90,0\n")
    montage = M.read_positions(path)
    assert np.allclose(montage.positions["TOP"], [0, 0, 1], atol=1e-9)
    assert np.allclose(montage.positions["SIDE"], [1, 0, 0], atol=1e-9)


def test_spline_recovers_a_held_out_channel():
    # A smooth field on the sphere is exactly what spherical splines model, so
    # leaving one electrode out and predicting it should be near-exact.
    montage = M.standard_montage(CH19)
    xyz = montage.coords(CH19)
    field = 3 * xyz[:, 0] + 2 * xyz[:, 1] ** 2 - xyz[:, 2]
    for target in ("C3", "Pz", "Fz"):
        i = CH19.index(target)
        keep = [j for j in range(len(CH19)) if j != i]
        est = float(M.interpolate(field[keep][:, None], xyz[keep], xyz[i:i + 1])[0, 0])
        assert abs(est - field[i]) < 0.05 * np.ptp(field), target


def test_spline_needs_three_good_channels():
    xyz = M.standard_montage(CH19).coords(CH19)
    with pytest.raises(ValueError, match="at least 3 good channels"):
        M.spline_weights(xyz[:2], xyz[3:4])
