from PIL import Image

from scripts.audit_modality_color import colored_fraction


def test_grayscale_is_not_mistaken_for_doppler_color():
    assert colored_fraction(Image.new("RGB", (16, 16), (150, 150, 150))) == 0


def test_red_blue_signal_is_detected_and_black_is_not_color():
    assert colored_fraction(Image.new("RGB", (16, 16), (230, 10, 20))) == 1
    assert colored_fraction(Image.new("RGB", (16, 16), (0, 0, 0))) == 0
