"""ขั้นที่ 3: วัดผลโมเดลบน Validation หรือ Test

python src/evaluate.py --split val --size 160
python src/evaluate.py --split test --size 160
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tqdm import tqdm

from common import DEFAULT_MODEL, ROOT, get_device, load_model, load_split, make_loader, open_rgb, to_char

# เครื่องแต่ละระบบมีฟอนต์ไทยคนละตัว matplotlib จะใช้ตัวแรกที่เจอ
installed = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
plt.rcParams['font.family'] = [f for f in ['Tahoma', 'Leelawadee UI', 'Thonburi', 'Noto Sans Thai', 'Loma', 'DejaVu Sans']
                               if f in installed]


@torch.inference_mode()
def predict_proba(model, loader, device):
    out = [model(x.to(device)).float().softmax(1).cpu().numpy() for x, _ in tqdm(loader, desc='ทำนาย')]
    return np.concatenate(out)


def plot_confusion(y, pred, chars, path):
    cm = confusion_matrix(y, pred, labels=range(len(chars)))
    row = cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(11, 10))
    ax.imshow(np.divide(cm, row, out=np.zeros(cm.shape), where=row > 0), cmap='Blues', vmin=0, vmax=1)
    for i, j in zip(*np.nonzero(cm)):
        ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=8,
                color='white' if cm[i, j] / row[i, 0] > 0.5 else '#b91c1c')
    ax.set_xticks(range(len(chars)), chars, fontsize=13)
    ax.set_yticks(range(len(chars)), chars, fontsize=13)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    ax.set_title('Confusion matrix (number of images, colour = share of actual class)')
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_errors(frame, y, prob, chars, path, limit=24):
    pred = prob.argmax(1)
    wrong = np.flatnonzero(y != pred)
    wrong = wrong[np.argsort(-prob[wrong].max(1))][:limit]
    if not len(wrong):
        return
    rows = int(np.ceil(len(wrong) / 8))
    fig, axes = plt.subplots(rows, 8, figsize=(14, 2.4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(open_rgb(ROOT / frame.path.iloc[i]))
        ax.set_title(f'{chars[y[i]]} → {chars[pred[i]]}  ({prob[i].max():.2f})', fontsize=12)
    fig.suptitle('Actual → Predicted (softmax score)')
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--size', type=int, help='ขนาดภาพ (ค่าเริ่มต้น = ขนาดที่ใช้ฝึก)')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--out', type=Path, default=ROOT / 'outputs' / 'evaluation')
    a = p.parse_args()

    device = get_device()
    model, names, trained_size = load_model(a.model, device)
    size = a.size or trained_size
    df = load_split()
    frame = df[df.split == a.split].reset_index(drop=True)
    start = time.perf_counter()
    prob = predict_proba(model, make_loader(frame, size, a.batch_size), device)
    seconds = time.perf_counter() - start

    y, pred, chars = frame.label.to_numpy(), prob.argmax(1), [to_char(n) for n in names]
    present = np.unique(y)
    metrics = dict(split=a.split, size=size, images=len(y), correct=int((y == pred).sum()),
                   accuracy=accuracy_score(y, pred),
                   # เฉลี่ย F1 เฉพาะคลาสที่มีภาพในชุดนี้ / เฉลี่ยทุกคลาสโดยคลาสที่ไม่มีภาพได้ 0
                   macro_f1_supported=f1_score(y, pred, labels=present, average='macro', zero_division=0),
                   macro_f1_all=f1_score(y, pred, labels=range(len(names)), average='macro', zero_division=0),
                   classes_with_images=len(present), classes_total=len(names),
                   images_per_second=round(len(y) / seconds, 1), device=str(device), torch=torch.__version__)
    a.out.mkdir(parents=True, exist_ok=True)
    stem = f'{a.split}_{size}px'
    (a.out / f'{stem}_metrics.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')
    report = classification_report(y, pred, labels=range(len(names)), target_names=chars, output_dict=True, zero_division=0)
    pd.DataFrame({c: report[c] for c in chars}).T.astype({'support': int}).round(4).to_csv(
        a.out / f'{stem}_per_class.csv', index_label='character', encoding='utf-8-sig')
    errors = frame.assign(actual=[chars[i] for i in y], predicted=[chars[i] for i in pred], score=prob.max(1).round(4))
    errors[y != pred][['path', 'actual', 'predicted', 'score']].sort_values('score', ascending=False).to_csv(
        a.out / f'{stem}_errors.csv', index=False, encoding='utf-8-sig')
    plot_confusion(y, pred, chars, a.out / f'{stem}_confusion_matrix.png')
    plot_errors(frame, y, prob, chars, a.out / f'{stem}_errors.png')
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
