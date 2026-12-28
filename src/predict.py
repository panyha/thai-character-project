"""ขั้นที่ 4: ทำนายภาพใหม่ (1 ภาพ = 1 ตัวอักษร)

python src/predict.py data/round2/161/bc_001sg_3_118.jpg
python src/predict.py โฟลเดอร์ภาพ --csv ผลทำนาย.csv
"""
import argparse
from pathlib import Path

import pandas as pd
import torch

from common import DEFAULT_MODEL, IMAGE_EXTENSIONS, get_device, load_model, make_transform, open_rgb, to_char


def main():
    p = argparse.ArgumentParser()
    p.add_argument('path', type=Path, help='ไฟล์ภาพ หรือโฟลเดอร์ที่มีภาพ')
    p.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    p.add_argument('--topk', type=int, default=3)
    p.add_argument('--csv', type=Path, help='บันทึกผลเป็น CSV')
    a = p.parse_args()

    if a.path.is_dir():
        files = sorted(f for f in a.path.rglob('*') if f.suffix.lower() in IMAGE_EXTENSIONS and f.name[:2] != '._')
    else:
        files = [a.path]
    if not files or not files[0].exists():
        raise SystemExit(f'ไม่พบภาพที่ {a.path}')

    device = get_device()
    model, names, size = load_model(a.model, device)
    transform, rows = make_transform(size), []
    with torch.inference_mode():
        for start in range(0, len(files), 32):
            batch = files[start:start + 32]
            prob = model(torch.stack([transform(open_rgb(f)) for f in batch]).to(device)).softmax(1).cpu()
            scores, ids = prob.topk(min(a.topk, len(names)))
            for f, s, i in zip(batch, scores.tolist(), ids.tolist()):
                rows.append(dict(file=str(f), character=to_char(names[i[0]]), class_name=names[i[0]], score=round(s[0], 4),
                                 top=' | '.join(f'{to_char(names[k])} {v:.1%}' for k, v in zip(i, s))))
    for r in rows[:20]:
        print(f"{r['file']}  ->  {r['character']}   [{r['top']}]")
    if len(rows) > 20:
        print(f'... ทั้งหมด {len(rows)} ภาพ')
    if a.csv:
        pd.DataFrame(rows).to_csv(a.csv, index=False, encoding='utf-8-sig')
        print('บันทึกแล้ว:', a.csv)


if __name__ == '__main__':
    main()
