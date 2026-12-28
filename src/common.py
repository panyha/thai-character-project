"""ส่วนกลางที่ทุกสคริปต์ใช้ร่วมกัน: path, ตัวแปลงภาพ, Dataset และการสร้าง/โหลดโมเดล"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision import transforms as T
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data' / 'round2'
SPLIT_CSV = ROOT / 'outputs' / 'data' / 'split_manifest.csv'
DEFAULT_MODEL = ROOT / 'models' / 'thai_effnetv2s_160.pt'
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
SEED = 42

# ค่าเฉลี่ยและส่วนเบี่ยงเบนของ ImageNet ต้องใช้ชุดเดียวกับตอนที่ backbone ถูกฝึกมา
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def to_char(class_name):
    """ชื่อโฟลเดอร์คือรหัส TIS-620 ฐานสิบ เช่น '161' -> 'ก'"""
    try:
        return bytes([int(class_name)]).decode('tis-620')
    except (ValueError, UnicodeDecodeError):
        return str(class_name)


def open_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert('RGB')


def border_color(im):
    """สีมัธยฐานของขอบภาพ ใช้เติมพื้นหลังให้กลืนกับภาพเดิม"""
    a = np.asarray(im)
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return tuple(np.median(edge, axis=0).astype('uint8').tolist())


class SquarePad:
    """เติมขอบให้เป็นสี่เหลี่ยมจัตุรัส ตัวอักษรจึงไม่ถูกยืดหรือถูกตัด"""

    def __call__(self, im):
        w, h = im.size
        s = max(w, h)
        pad = ((s - w) // 2, (s - h) // 2, (s - w + 1) // 2, (s - h + 1) // 2)
        return ImageOps.expand(im, pad, fill=border_color(im))


class GentleAffine:
    """หมุน เลื่อน ย่อขยาย และเฉียงเล็กน้อยแบบสุ่ม ใช้กับชุด Train เท่านั้น"""

    def __call__(self, im):
        params = T.RandomAffine.get_params((-8, 8), (0.04, 0.04), (0.90, 1.10), (-4, 4), list(im.size))
        return TF.affine(im, *params, interpolation=T.InterpolationMode.BILINEAR, fill=border_color(im))


def make_transform(size, augment=False):
    steps = [SquarePad(), T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR)]
    if augment:  # ไม่มีการกลับซ้ายขวา/บนล่าง เพราะอักษรจะเปลี่ยนรูป
        steps += [GentleAffine(), T.ColorJitter(brightness=0.12, contrast=0.15)]
    return T.Compose(steps + [T.ToTensor(), T.Normalize(MEAN, STD)])


class ThaiDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = list(paths), list(labels), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(open_rgb(self.paths[i])), int(self.labels[i])


def make_loader(frame, size, batch_size, training=False, workers=0):
    dataset = ThaiDataset([ROOT / p for p in frame.path], frame.label, make_transform(size, augment=training))
    return DataLoader(dataset, batch_size=batch_size, shuffle=training, num_workers=workers,
                      pin_memory=torch.cuda.is_available())


def load_split():
    if not SPLIT_CSV.exists():
        raise SystemExit('ยังไม่มีไฟล์แบ่งชุดข้อมูล ให้รัน python src/prepare_data.py ก่อน')
    return pd.read_csv(SPLIT_CSV, dtype={'class_name': str})


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def build_model(num_classes, pretrained=False):
    """EfficientNetV2-S ที่เปลี่ยนชั้นสุดท้ายจาก 1,000 คลาสเป็นจำนวนคลาสของเรา"""
    weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_v2_s(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


def load_model(path, device):
    """คืน (โมเดล, รายชื่อคลาส, ขนาดภาพที่ใช้ฝึก)"""
    ck = torch.load(path, map_location='cpu', weights_only=True)
    model = build_model(len(ck['class_names']))
    # ไฟล์ใน models/ เก็บเป็น float16 เพื่อลดขนาด จึงแปลงกลับเป็น float32 ก่อนใช้
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck['state_dict'].items()})
    return model.to(device).eval(), ck['class_names'], ck['size']
