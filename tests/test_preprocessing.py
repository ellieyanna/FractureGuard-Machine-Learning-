import numpy as np
import pytest

from fractureguard.preprocessing import ImageError, load_image, preprocess, save_image


def test_preprocess_resizes_and_increases_contrast(xray):
    result = preprocess(xray, 640)
    assert result.shape == (640, 640, 3)
    assert result.dtype == np.uint8
    assert np.ptp(result) > np.ptp(xray)


def test_preprocess_does_not_modify_its_input(xray):
    original = xray.copy()
    preprocess(xray, 64)
    np.testing.assert_array_equal(xray, original)


def test_preprocess_rejects_grayscale_arrays():
    with pytest.raises(ImageError):
        preprocess(np.zeros((10, 10), dtype=np.uint8))


def test_save_and_load_keep_rgb_order_and_support_unicode_paths(tmp_path):
    red = np.zeros((8, 8, 3), dtype=np.uint8)
    red[..., 0] = 255
    path = tmp_path / "radiografía" / "red.png"
    save_image(path, red)
    np.testing.assert_array_equal(load_image(path), red)


@pytest.mark.parametrize("content", [b"", b"not an image"])
def test_load_rejects_unreadable_files(tmp_path, content):
    path = tmp_path / "bad.png"
    path.write_bytes(content)
    with pytest.raises(ImageError):
        load_image(path)


def test_load_rejects_missing_files(tmp_path):
    with pytest.raises(ImageError):
        load_image(tmp_path / "missing.png")
