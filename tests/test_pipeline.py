import sys
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import SquarePad, load_split, make_transform, to_char  # noqa: E402
from prepare_data import split_indices  # noqa: E402


def fake(counts):
    return pd.DataFrame({'label': [i for i, n in enumerate(counts) for _ in range(n)]})


def test_split_covers_everything_without_overlap():
    frame = fake([1, 2, 3, 100, 4863])
    parts = split_indices(frame)
    ids = parts['train'] + parts['val'] + parts['test']
    assert sorted(ids) == list(range(len(frame)))


def test_rare_classes():
    parts = split_indices(fake([1, 2, 3]))
    assert 0 in parts['train']                                   # คลาสภาพเดียวอยู่ใน Train
    assert len({1, 2} & set(parts['test'])) == 0                 # คลาสสองภาพไม่มี Test
    assert all(len({3, 4, 5} & set(parts[k])) == 1 for k in parts)


def test_split_is_repeatable():
    assert split_indices(fake([50, 60])) == split_indices(fake([50, 60]))


def test_same_image_never_crosses_splits():
    assert load_split().groupby('hash').split.nunique().max() == 1


def test_class_name_to_thai_character():
    assert to_char('161') == 'ก' and to_char('195') == 'ร'


def test_image_becomes_square_without_stretching():
    im = Image.new('RGB', (12, 18), 'white')
    assert SquarePad()(im).size == (18, 18)
    assert tuple(make_transform(160)(im).shape) == (3, 160, 160)
