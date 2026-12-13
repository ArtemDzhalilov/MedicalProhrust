import numpy as np
import SimpleITK as sitk

from scripts.audit_picai_slice_coverage import (
    lesion_count_by_plane,
    same_axial_planes,
    selected_fields,
)


def test_axial_planes_can_match_at_different_in_plane_resolutions():
    gland = sitk.Image([12, 12, 18], sitk.sitkUInt8)
    lesion = sitk.Image([6, 6, 18], sitk.sitkUInt8)
    lesion.SetSpacing((2, 2, 1))
    assert same_axial_planes(lesion, gland)
    lesion.SetOrigin((0, 0, 1))
    assert not same_axial_planes(lesion, gland)


def test_coverage_counts_regions_once_across_selected_planes():
    values = np.zeros((10, 8, 8), dtype=np.uint8)
    values[2:4, 1, 1] = 2
    values[7, 3, 3] = 2
    values[7, 3, 4] = 3  # Adjacent regions with different label values stay separate.
    regions = lesion_count_by_plane(sitk.GetImageFromArray(values), (2, 3, 4, 5))
    result = selected_fields(regions, [0, 2, 3, 5, 9], [3, 4, 6, 7, 8], False)
    assert len(regions) == 3
    assert result["full_lesions"] == 1
    assert result["gland_lesions"] == 3
