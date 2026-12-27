import pytest
import yaml

from fractureguard.config import PROJECT_ROOT
from fractureguard.dataset import DatasetError, has_label, label_path, load_dataset
from fractureguard.preprocessing import load_image, save_image
from scripts.build_sample_dataset import pick_evenly
from scripts.prepare_dataset import prepare_dataset

BOX = "0 0.5 0.5 0.2 0.2\n"


@pytest.fixture
def dataset_yaml(tmp_path, xray):
    root = tmp_path / "raw"
    for name in ("a.png", "a.jpg", "background.png"):
        save_image(root / "images" / "train" / name, xray)
    (root / "labels" / "train").mkdir(parents=True)
    (root / "labels" / "train" / "a.txt").write_text(BOX, encoding="utf-8")
    path = root / "dataset.yaml"
    path.write_text(yaml.safe_dump({"train": "images/train", "names": ["fracture"]}), "utf-8")
    return path


def test_prepare_dataset_writes_processed_images_and_labels(dataset_yaml, tmp_path):
    prepared = load_dataset(prepare_dataset(dataset_yaml, tmp_path / "prepared", 64))
    images = prepared.images("train")
    assert [path.name for path in images] == ["a_jpg.png", "a_png.png", "background_png.png"]
    assert load_image(images[0]).shape == (64, 64, 3)
    assert label_path(images[0]).read_text(encoding="utf-8") == BOX
    assert [has_label(path, [0]) for path in images] == [True, True, False]
    assert not has_label(images[0], [1])


def test_prepare_dataset_will_not_overwrite(dataset_yaml, tmp_path):
    prepare_dataset(dataset_yaml, tmp_path / "prepared", 64)
    with pytest.raises(DatasetError, match="not empty"):
        prepare_dataset(dataset_yaml, tmp_path / "prepared", 64)


def test_prepare_dataset_requires_labels(dataset_yaml, tmp_path):
    (dataset_yaml.parent / "labels" / "train" / "a.txt").unlink()
    with pytest.raises(DatasetError, match="Boxes are required"):
        prepare_dataset(dataset_yaml, tmp_path / "prepared", 64)


def test_unknown_split_is_rejected(dataset_yaml):
    with pytest.raises(DatasetError, match="not defined"):
        load_dataset(dataset_yaml).images("test")


def test_bundled_sample_is_complete_and_balanced():
    dataset = load_dataset(PROJECT_ROOT / "sample_data" / "dataset.yaml")
    for split, size in {"train": 60, "val": 20, "test": 20}.items():
        images = dataset.images(split)
        assert len(images) == size
        assert all(label_path(path).is_file() for path in images)
        assert sum(has_label(path, [0]) for path in images) == size // 2


def test_pick_evenly_spreads_over_the_list():
    assert pick_evenly(list("abcdefgh"), 4) == ["a", "c", "e", "g"]
    with pytest.raises(DatasetError):
        pick_evenly(["a"], 2)
