import io
import zipfile

import numpy as np
import pytest
import SimpleITK as sitk

from scripts.picai_remote import decode_member
from scripts.prepare_picai import choose_levels, resample_study, select_studies


def test_earliest_study_is_independent_of_diagnosis_and_input_order():
    rows = [
        dict(patient_id="a", study_id="2", mri_date="2021-01-01", case_csPCa="YES"),
        dict(patient_id="a", study_id="1", mri_date="2020-01-01", case_csPCa="NO"),
    ]
    assert select_studies(rows)[0]["study_id"] == "1"
    for row in rows:
        row["case_csPCa"] = "YES" if row["case_csPCa"] == "NO" else "NO"
    assert select_studies(rows[::-1])[0]["study_id"] == "1"


def test_levels_use_common_geometric_support_only():
    support = np.ones((3, 21, 8, 8), dtype=bool)
    support[1, :3] = False
    support[2, 18:] = False
    levels = choose_levels(support)
    assert len(set(levels)) == 5
    assert levels.min() >= 3 and levels.max() <= 17
    support[:] = False
    with pytest.raises(ValueError, match="Fewer than 5"):
        choose_levels(support)


@pytest.mark.parametrize("angle", [0.0, np.pi / 4])
def test_physical_resampling_preserves_values_and_common_planes(angle):
    z, y, x = np.mgrid[:15, :20, :20]
    array = (x + y + z * 10).astype(np.float32)
    images = {}
    for index, modality in enumerate(["t2w", "hbv", "adc"]):
        image = sitk.GetImageFromArray(array + 100 * index)
        image.SetSpacing((1, 1, 3))
        c, s = np.cos(angle), np.sin(angle)
        image.SetDirection((1, 0, 0, 0, c, s, 0, -s, c))
        images[modality] = image
    prepared, valid, geometry, grid = resample_study(images)
    assert prepared.shape == valid.shape == (3, 5, 256, 256)
    assert prepared.dtype == np.float32
    assert len(grid["plane_centers_lps"]) == 5
    common = valid.all(axis=0)
    assert np.allclose((prepared[1] - prepared[0])[common], 100, atol=1e-4)
    assert np.allclose((prepared[2] - prepared[0])[common], 200, atol=1e-4)
    assert geometry["adc"]["spacing"] == (1, 1, 3)


def test_selected_zip_member_crc_detects_corruption():
    buffer = io.BytesIO()
    content = b"MRI data" * 100
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("case.mha", content)
    with zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as archive:
        info = archive.infolist()[0]
    entry = dict(
        size=info.file_size,
        compressed_size=info.compress_size,
        crc32=info.CRC,
        method=info.compress_type,
    )
    assert decode_member(buffer.getvalue(), entry) == content
    corrupted = bytearray(buffer.getvalue())
    corrupted[50] ^= 1
    with pytest.raises(ValueError, match="CRC32"):
        decode_member(corrupted, entry)


def test_adjacent_zip_members_are_coalesced_without_unwanted_data(tmp_path, monkeypatch):
    import scripts.picai_remote as remote

    buffer = io.BytesIO()
    contents = {
        "t2w.mha": b"t2-data",
        "filler": b"x" * 100000,
        "hbv.mha": b"hbv-data",
        "adc.mha": b"adc-data",
    }
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, content in contents.items():
            archive.writestr(name, content)
    blob = buffer.getvalue()
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        infos = archive.infolist()
    entries = {}
    for i, info in enumerate(infos):
        if info.filename == "filler":
            continue
        entries[info.filename.split(".")[0]] = dict(
            offset=info.header_offset,
            compressed_size=info.compress_size,
            size=info.file_size,
            crc32=info.CRC,
            method=info.compress_type,
            next_offset=infos[i + 1].header_offset if i + 1 < len(infos) else len(blob),
        )
    calls = []

    def fetch(url, size, start, stop):
        calls.append((start, stop))
        return blob[start : stop + 1]

    monkeypatch.setattr(remote, "fetch_range", fetch)
    hashes = remote.extract_members(dict(url="unused", archive_size=len(blob)), entries, tmp_path)
    assert len(calls) == 2
    assert set(hashes) == {"t2w", "hbv", "adc"}
    for modality in hashes:
        assert (tmp_path / f"{modality}.mha").read_bytes() == contents[f"{modality}.mha"]
    assert not (tmp_path / "filler").exists()


def test_constant_plane_fallback_keeps_five_distinct_images_without_labels():
    z, y, x = np.mgrid[:15, :20, :20]
    array = (x + y + z * 10).astype(np.float32)
    arrays = {m: array.copy() for m in ["t2w", "hbv", "adc"]}
    arrays["hbv"][1] = 0  # This is selected by the original geometric quantiles.
    images = {m: sitk.GetImageFromArray(a) for m, a in arrays.items()}
    prepared, valid, geometry, grid = resample_study(images)
    assert grid["constant_plane_fallback"]
    assert 1 not in grid["t2_z_indices"]
    assert len(set(grid["t2_z_indices"])) == 5
    assert all(
        np.ptp(prepared[m, j][valid[m, j].astype(bool)]) > 0 for m in range(3) for j in range(5)
    )
