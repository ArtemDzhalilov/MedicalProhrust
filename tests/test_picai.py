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


@pytest.mark.parametrize("series", ["t2w", "hbv", "adc"])
def test_single_series_uses_its_own_geometry_and_ignores_other_series(series):
    z, y, x = np.mgrid[:21, :12, :14]
    volume = (10 * z + 2 * y + x).astype(np.float32)
    volume[2] = 0  # The 10% level triggers selection among usable planes.
    image = sitk.GetImageFromArray(volume)
    image.SetSpacing((0.7, 0.8, 4))
    image.SetOrigin((20, -8, 100))

    only = resample_study({series: image}, series=series)
    unusable_other_series = {key: None for key in ["t2w", "hbv", "adc"] if key != series}
    combined = resample_study({**unusable_other_series, series: image}, series=series)

    images, valid, geometry, grid = only
    assert np.array_equal(images, combined[0])
    assert np.array_equal(valid, combined[1])
    assert (geometry, grid) == combined[2:]
    assert images.shape == valid.shape == (1, 5, 256, 256)
    assert images.dtype == np.float32
    assert set(geometry) == {series}
    assert grid["reference_series"] == series
    assert grid["constant_plane_fallback"]
    assert len(set(grid["z_indices"])) == 5
    assert 2 not in grid["z_indices"]
    assert [point[2] for point in grid["plane_centers_lps"]] == [
        100 + 4 * idx for idx in grid["z_indices"]
    ]


def test_single_series_preparation_extracts_one_member_and_reuses_receipt(tmp_path, monkeypatch):
    import json

    from scripts import prepare_picai

    metadata = tmp_path / "metadata"
    (metadata / "temporary").mkdir(parents=True)
    output = tmp_path / "processed" / "picai"
    single = output.parent / "picai_single_adc"
    for folder in ("patients", "receipts"):
        (single / folder).mkdir(parents=True)
    monkeypatch.setattr(prepare_picai, "ROOT", tmp_path)
    monkeypatch.setattr(prepare_picai, "METADATA", metadata)
    monkeypatch.setattr(prepare_picai, "OUTPUT", output)

    adc_entry = {"name": "1_2_adc.mha"}
    calls = []

    def extract(index, entries, destination):
        calls.append(entries)
        z, y, x = np.mgrid[:9, :8, :8]
        image = sitk.GetImageFromArray((z + y + x).astype(np.float32))
        sitk.WriteImage(image, str(destination / "adc.mha"))
        return {"adc": "source-hash"}

    monkeypatch.setattr(prepare_picai, "extract_members", extract)
    row = dict(patient_id="1", study_id="2", case_csPCa="YES", center="test")
    entries = {("1", "2"): {"adc": (3, adc_entry)}}
    indexes = {3: {}}

    result = prepare_picai.process_patient(row, entries, indexes, series="adc")
    assert result["images"] == 5
    assert result["split"] == "val"
    assert result == prepare_picai.process_patient(row, {}, {}, series="adc")
    assert calls == [{"adc": adc_entry}]
    assert not output.exists()
    with np.load(tmp_path / result["npz_path"], allow_pickle=False) as arrays:
        assert arrays["images"].shape == (1, 5, 256, 256)
    receipt = json.loads((single / "receipts" / "1_2.json").read_text())
    assert receipt["source_zip_members"] == {"adc": adc_entry}
    assert receipt["output_grid"]["reference_series"] == "adc"


def test_prostate_selection_uses_gland_levels_and_checks_native_grid():
    z, y, x = np.mgrid[:21, :12, :14]
    image = sitk.GetImageFromArray((10 * z + 2 * y + x).astype(np.float32))
    image.SetSpacing((0.7, 0.8, 4))
    mask = sitk.GetImageFromArray(((z >= 8) & (z <= 14)).astype(np.uint8))
    mask.CopyInformation(image)

    grid = resample_study({"t2w": image}, series="t2w", prostate_mask=mask)[3]
    assert grid["z_indices"] == [9, 10, 11, 12, 13]
    assert not grid["prostate_selection_fallback"]

    mask.SetOrigin((0, 0, 4))
    with pytest.raises(ValueError, match="native series grid"):
        resample_study({"t2w": image}, series="t2w", prostate_mask=mask)


def test_prostate_selection_records_fallback_when_fewer_than_five_planes():
    z, y, x = np.mgrid[:21, :12, :14]
    image = sitk.GetImageFromArray((z + y + x).astype(np.float32))
    mask = sitk.GetImageFromArray((z == 10).astype(np.uint8))
    baseline = resample_study({"t2w": image}, series="t2w")[3]
    grid = resample_study({"t2w": image}, series="t2w", prostate_mask=mask)[3]
    assert grid["z_indices"] == baseline["z_indices"]
    assert grid["prostate_selection_fallback"]
