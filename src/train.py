"""ขั้นที่ 2: เทรนโมเดล 3 ช่วง (head -> finetune -> highres) แนะนำให้ใช้ GPU

python src/train.py                 เริ่มเทรนใหม่จาก ImageNet weights
python src/train.py --resume        ทำต่อจาก epoch ล่าสุดเมื่อเครื่องดับหรือกดหยุด
python src/train.py --init models/thai_effnetv2s_160.pt --stages highres
                                    ต่อยอดจากโมเดลที่มี เฉพาะช่วงภาพใหญ่
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from tqdm import tqdm

from common import ROOT, SEED, build_model, get_device, load_model, load_split, make_loader

# ชื่อช่วง: (จำนวน epoch, ขนาดภาพ, learning rate ของหัว, ฝึกเฉพาะหัวหรือไม่)
STAGES = {'head': (2, 160, 1e-3, True), 'finetune': (18, 160, 5e-4, False), 'highres': (5, 224, 1e-4, False)}
PATIENCE = 5


def run_epoch(model, loader, criterion, device, num_classes, optimizer=None, scaler=None, head_only=False):
    training = optimizer is not None
    model.train(training)
    if training and head_only:
        model.features.eval()  # ไม่ให้ BatchNorm ของส่วนที่ freeze เปลี่ยนค่า
    amp, total, ys, preds = device.type == 'cuda', 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            total += loss.item() * len(y)
            ys += y.tolist()
            preds += logits.argmax(1).tolist()
    return dict(loss=total / len(ys), accuracy=accuracy_score(ys, preds),
                macro_f1=f1_score(ys, preds, labels=range(num_classes), average='macro', zero_division=0))


def save_atomic(obj, path):
    """เขียนไฟล์ชั่วคราวก่อนแล้วค่อยแทนที่ ถ้าไฟดับระหว่างเขียน ไฟล์เดิมจะไม่เสีย"""
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'runs' / 'run1', help='ใช้ชื่อใหม่ทุกครั้งที่ทดลอง')
    p.add_argument('--stages', nargs='+', choices=STAGES, default=list(STAGES))
    p.add_argument('--init', type=Path, help='เริ่มจากโมเดลที่ฝึกแล้ว แทน ImageNet')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--batch-size', type=int, default=32, help='ลดเป็น 16 หรือ 8 ถ้า GPU memory ไม่พอ')
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--epochs', type=int, help='จำกัดจำนวน epoch ต่อช่วง (ใช้ทดสอบ)')
    p.add_argument('--limit', type=int, help='ใช้ภาพแค่ N ภาพต่อชุด (ใช้ทดสอบ)')
    a = p.parse_args()

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = get_device()
    print('อุปกรณ์:', device, '' if device.type == 'cuda' else '(CPU ช้ามาก แนะนำ Google Colab GPU)')

    df = load_split()
    names = df.drop_duplicates('label').sort_values('label').class_name.tolist()
    train_df, val_df = df[df.split == 'train'], df[df.split == 'val']
    if a.limit:
        train_df = train_df.sample(min(a.limit, len(train_df)), random_state=SEED)
        val_df = val_df.sample(min(a.limit, len(val_df)), random_state=SEED)

    last_path = a.out / 'last.pt'
    if a.resume and not last_path.exists():
        raise SystemExit(f'ไม่พบ {last_path} ให้เริ่มเทรนโดยไม่ใส่ --resume')
    if not a.resume and last_path.exists():
        raise SystemExit(f'{a.out} มีผลเดิมอยู่ ใส่ --resume เพื่อทำต่อ หรือเปลี่ยน --out')
    a.out.mkdir(parents=True, exist_ok=True)

    last = torch.load(last_path, map_location='cpu', weights_only=True) if a.resume else None
    if last:
        a.stages = last['stages']
        model = build_model(len(names))
        model.load_state_dict(last['model'])
    elif a.init:
        model, init_names, _ = load_model(a.init, device)
        if init_names != names:
            raise SystemExit('รายชื่อคลาสของโมเดลไม่ตรงกับข้อมูล')
    else:
        model = build_model(len(names), pretrained=True)
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    history = last['history'] if last else []
    first_stage = last['stage_index'] if last else 0

    for si in range(first_stage, len(a.stages)):
        stage = a.stages[si]
        epochs, size, lr, head_only = STAGES[stage]
        epochs = a.epochs or epochs
        for param in model.features.parameters():
            param.requires_grad = not head_only
        groups = [{'params': model.classifier.parameters(), 'lr': lr}]
        if not head_only:
            groups.append({'params': model.features.parameters(), 'lr': lr * 0.1})
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
        start_epoch, best, stale = 0, (-1.0, -1.0), 0
        if last and si == first_stage:
            optimizer.load_state_dict(last['optimizer'])
            scheduler.load_state_dict(last['scheduler'])
            scaler.load_state_dict(last['scaler'])
            start_epoch, best, stale = last['epoch'], tuple(last['best']), last['stale']

        train_dl = make_loader(train_df, size, a.batch_size, training=True, workers=a.workers)
        val_dl = make_loader(val_df, size, a.batch_size, workers=a.workers)
        best_path = a.out / f'best_{stage}.pt'
        for epoch in range(start_epoch, epochs):
            if stale >= PATIENCE:
                print('หยุดก่อนกำหนด: Validation ไม่ดีขึ้น', PATIENCE, 'รอบติดกัน')
                break
            start = time.perf_counter()
            tr = run_epoch(model, train_dl, criterion, device, len(names), optimizer, scaler, head_only)
            va = run_epoch(model, val_dl, criterion, device, len(names))
            scheduler.step()
            history.append(dict(stage=stage, epoch=epoch + 1, size=size, seconds=time.perf_counter() - start,
                                **{f'train_{k}': float(v) for k, v in tr.items()},
                                **{f'val_{k}': float(v) for k, v in va.items()}))
            pd.DataFrame(history).to_csv(a.out / 'history.csv', index=False)
            key = (float(va['accuracy']), float(va['macro_f1']))
            if key > best:
                best, stale = key, 0
                state = {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()}
                save_atomic(dict(state_dict=state, class_names=names, size=size), best_path)
            else:
                stale += 1
            save_atomic(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                             scaler=scaler.state_dict(), stages=a.stages, stage_index=si, epoch=epoch + 1,
                             best=list(best), stale=stale, history=history), last_path)
            print(f"{stage} {epoch + 1}/{epochs} | train {tr['accuracy']:.4f} | val {va['accuracy']:.4f} "
                  f"| val F1 {va['macro_f1']:.4f} | {history[-1]['seconds']:.0f} วินาที")
        # เริ่มช่วงถัดไปจาก epoch ที่ดีที่สุด ไม่ใช่ epoch สุดท้าย
        model = load_model(best_path, device)[0]

    print('เสร็จแล้ว โมเดลอยู่ใน', a.out)


if __name__ == '__main__':
    main()
