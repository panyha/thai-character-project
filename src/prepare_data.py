"""ขั้นที่ 1: ตรวจภาพทุกไฟล์ ตัดภาพซ้ำ/label ขัดแย้ง แล้วแบ่ง Train / Validation / Test

python src/prepare_data.py
"""
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from tqdm import tqdm

from common import DATA_DIR, IMAGE_EXTENSIONS, ROOT, SEED, SPLIT_CSV, open_rgb, to_char

OUT = SPLIT_CSV.parent


def inspect_image(path):
    row = dict(path=path.relative_to(ROOT).as_posix(), class_name=path.parent.name)
    try:
        im = open_rgb(path)
        # hash จากขนาดและพิกเซล ไม่ใช่จากไฟล์ จึงจับภาพซ้ำที่ชื่อไฟล์ต่างกันได้
        digest = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
        return dict(row, width=im.width, height=im.height, hash=digest, error='')
    except Exception as e:
        return dict(row, error=str(e))


def split_indices(frame, test_fraction=0.05, val_fraction=0.20, seed=SEED):
    """แบ่งภายในแต่ละคลาส คลาสที่มีภาพเดียวอยู่ใน Train เท่านั้น"""
    rng = np.random.default_rng(seed)
    parts = {'train': [], 'val': [], 'test': []}
    for _, group in frame.groupby('label'):
        ids = rng.permutation(group.index.to_numpy()).tolist()
        n = len(ids)
        n_test = min(n - 2, max(1, round(n * test_fraction))) if test_fraction > 0 and n >= 3 else 0
        rest = n - n_test
        n_val = min(rest - 1, max(1, round(rest * val_fraction))) if rest >= 2 else 0
        parts['test'] += ids[:n_test]
        parts['val'] += ids[n_test:n_test + n_val]
        parts['train'] += ids[n_test + n_val:]
    return parts


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # เรียงตามตัวอักษรของ path แบบเดียวกันทุกระบบปฏิบัติการ เพื่อให้แบ่งชุดได้ผลเดิม
    paths = sorted((p for p in DATA_DIR.rglob('*') if p.suffix.lower() in IMAGE_EXTENSIONS and p.name[:2] != '._'),
                   key=lambda p: p.as_posix())
    if not paths:
        raise SystemExit(f'ไม่พบภาพใน {DATA_DIR}')
    with ThreadPoolExecutor(8) as pool:
        audit = pd.DataFrame(tqdm(pool.map(inspect_image, paths), total=len(paths), desc='ตรวจภาพ'))

    valid = audit[audit.error == '']
    labels_per_hash = valid.groupby('hash').class_name.nunique()
    conflict = valid.hash.isin(labels_per_hash[labels_per_hash > 1].index)
    valid[conflict].to_csv(OUT / 'label_conflicts.csv', index=False)
    df = valid[~conflict].drop_duplicates('hash').reset_index(drop=True)

    names = sorted(df.class_name.unique(), key=int)
    df['label'] = df.class_name.map({name: i for i, name in enumerate(names)})
    for name, ids in split_indices(df).items():
        df.loc[ids, 'split'] = name
    assert df.groupby('hash').split.nunique().max() == 1, 'พบภาพเดียวกันอยู่ข้ามชุด'
    df.drop(columns='error').to_csv(SPLIT_CSV, index=False)

    table = pd.crosstab(df.class_name, df.split).reindex(index=names, columns=['train', 'val', 'test'], fill_value=0)
    table.insert(0, 'character', [to_char(n) for n in names])
    table['total'] = table[['train', 'val', 'test']].sum(axis=1)
    table.to_csv(OUT / 'split_counts.csv', encoding='utf-8-sig')

    print(table.to_string())
    print(f'\nทั้งหมด {len(audit):,} | เปิดไม่ได้ {len(audit) - len(valid):,} | label ขัดแย้ง {conflict.sum():,} '
          f'| ใช้จริง {len(df):,} ภาพ {len(names)} คลาส')
    print(df.split.value_counts().to_string())


if __name__ == '__main__':
    main()
