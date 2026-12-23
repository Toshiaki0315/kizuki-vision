"""Loading images from disk (methods/images.py)."""
from __future__ import annotations

import numpy as np

from methods import images


def test_load_image_returns_scaled_rgb(image_dirs):
    train_dir, _ = image_dirs
    img = images.load_image(str(train_dir / "ok_00.png"), size=16)
    assert img.shape == (16, 16, 3)
    assert 0.0 <= img.min() and img.max() <= 1.0


def test_load_image_accepts_width_height(image_dirs):
    train_dir, _ = image_dirs
    img = images.load_image(str(train_dir / "ok_00.png"), size=(20, 12))
    assert img.shape == (12, 20, 3)
    assert images.load_folder(str(train_dir), size=(20, 12))[0][1].shape == (12, 20, 3)


def test_load_image_scales_16_bit_greyscale(tmp_path):
    from PIL import Image
    arr = np.full((16, 16), 30000, np.uint16)
    arr[4:12, 4:12] = 5000
    Image.fromarray(arr).save(tmp_path / "a.png")
    img = images.load_image(str(tmp_path / "a.png"), size=16)
    assert img.shape == (16, 16, 3)
    np.testing.assert_allclose(img[0, 0], 30000 / 65535, atol=1e-3)
    np.testing.assert_allclose(img[8, 8], 5000 / 65535, atol=1e-3)
    # Resizing overshoots at sharp edges; the values still stay in range.
    arr[:] = 0
    arr[4:12, 4:12] = 65535
    Image.fromarray(arr).save(tmp_path / "b.png")
    img = images.load_image(str(tmp_path / "b.png"), size=11)
    assert img.min() >= 0.0 and img.max() <= 1.0


def test_load_image_follows_the_exif_orientation(tmp_path):
    from PIL import Image
    arr = np.zeros((20, 40, 3), np.uint8)
    arr[:, :20] = 255  # white on the left as stored
    exif = Image.Exif()
    exif[0x0112] = 6  # shown turned 90 degrees clockwise: white on top
    path = tmp_path / "photo.jpg"
    Image.fromarray(arr).save(path, exif=exif, quality=95)
    assert images.image_size(path) == (20, 40)
    img = images.load_image(str(path), size=(20, 40))
    assert img[:15].min() > 0.9 and img[25:].max() < 0.1


def test_image_files_skips_hidden_and_other_files(image_dirs):
    train_dir, _ = image_dirs
    (train_dir / "._ok_00.png").write_bytes(b"\x00\x05\x16\x07")  # what macOS leaves on external disks
    (train_dir / "notes.txt").write_text("x")
    names = [p.name for p in images.image_files(train_dir)]
    assert names == ["ok_00.png", "ok_01.png", "ok_02.png", "ok_03.png"]
    assert [n for n, _ in images.load_folder(str(train_dir), size=16)] == names
