# Thai Character Recognition

จำแนกภาพพยัญชนะไทย 31 ตัวด้วย CNN (EfficientNetV2-S + transfer learning)

*Classifies cropped images of 31 Thai consonants with a fine-tuned EfficientNetV2-S. Test accuracy is 99.53% on 1,489 held-out images. The split is random by image, not by source page, so expect lower accuracy on unseen documents.*

![จำนวนภาพแต่ละตัวอักษร](docs/images/class_distribution.png)

## ผลลัพธ์

| ชุดข้อมูล | ภาพ | ทำนายถูก | Accuracy | Macro-F1* |
|---|---:|---:|---:|---:|
| Validation | 5,653 | 5,617 | 99.36% | 0.993 |
| **Test** | **1,489** | **1,482** | **99.53%** | **0.995** |

\* เฉลี่ยเฉพาะ 29 คลาสที่มีภาพในชุดนั้น ถ้านับครบ 31 คลาสโดยให้ ฃ และ ฑ เป็น 0 จะได้ 0.929 และ 0.931

โมเดลที่วัดคือ checkpoint จาก finetune epoch 3 ที่ภาพ 160×160 การเทรนถูกหยุดระหว่าง finetune epoch 5 จึงยังไม่ได้ฝึกช่วงภาพ 224×224

## ข้อจำกัดที่ต้องรู้ก่อนอ้างตัวเลข

- **คะแนนอาจสูงกว่าการใช้งานจริง** การแบ่งชุดสุ่มทีละภาพ และ 99.9% ของภาพ Test มีภาพที่ชื่อไฟล์ขึ้นต้นเหมือนกันอยู่ใน Train ซึ่งน่าจะมาจากหน้าเอกสารเดียวกัน
- **มี 31 คลาส** โจทย์เดิมต้องการ 72 คลาส โมเดลนี้อ่านสระ วรรณยุกต์ ตัวเลข และพยัญชนะที่เหลือไม่ได้
- **ฃ และ ฑ มีภาพเดียว** จึงอยู่ใน Train เท่านั้นและยังวัดผลไม่ได้ ส่วน ฉ ฏ ฒ ฝ มีภาพ Test แค่ตัวละ 2 ภาพ
- **label บางภาพน่าจะผิด** เช่น `186/be_017sg_7_260.jpg` ระบุว่าเป็น บ แต่ภาพเป็น น

## เริ่มใช้งาน

ต้องมี Python 3.10 ขึ้นไป

```bash
git clone https://github.com/panyha/thai-character-project.git
cd thai-character-project
pip install -r requirements.txt

python src/predict.py path/to/image.jpg   # ทำนาย 1 ภาพ (ครอปมาแล้วทีละตัว)
```

**ชุดภาพไม่ได้อยู่ใน repo เพราะเผยแพร่ไม่ได้** การทำนายใช้โมเดลที่แนบมาได้เลย แต่การเตรียมข้อมูล เทรน และวัดผลซ้ำ ต้องวางชุดภาพไว้ที่ `data/round2/<รหัส>/*.jpg` ก่อน

ขั้นตอนทั้งหมด:

| ขั้น | คำสั่ง | ได้อะไร |
|---|---|---|
| 1. เตรียมข้อมูล | `python src/prepare_data.py` | ตารางแบ่ง Train/Val/Test |
| 2. เทรน | `python src/train.py` | โมเดลใน `runs/run1/` (ควรใช้ GPU) |
| 3. วัดผล | `python src/evaluate.py --split val` | metrics, confusion matrix, ภาพที่ทายผิด |
| 4. ทำนาย | `python src/predict.py <ภาพหรือโฟลเดอร์>` | ตัวอักษรและคะแนน |

**คำอธิบายละเอียดทุกขั้นอยู่ใน [คู่มือภาษาไทย](docs/MANUAL_TH.md)**

## โครงสร้าง

```text
data/round2/<รหัส>/*.jpg   ที่วางชุดภาพ 30,002 ไฟล์ (ไม่ได้อยู่ใน repo)
data/labels.csv            ตารางรหัสโฟลเดอร์ -> ตัวอักษร
src/                       โค้ดทั้งหมด
models/                    โมเดลที่ฝึกแล้ว (float16, 41 MB)
outputs/                   ผลแบ่งชุด ประวัติการเทรน และผลประเมิน
notebooks/                 โน้ตบุ๊กต้นฉบับพร้อม output จากการเทรน
tests/                     ชุดทดสอบอัตโนมัติ (python -m pytest)
docs/MANUAL_TH.md          คู่มือ
```

## แหล่งข้อมูลและสิทธิ์ใช้งาน

ชุดภาพ `round2` ใช้เพื่อการศึกษาและวิจัยได้ แต่ห้ามเผยแพร่ต่อ repo นี้จึงไม่มีภาพจากชุดข้อมูล และไม่มีลิงก์ดาวน์โหลดให้

*The image dataset may be used for study and research but not redistributed, so it is not included here.*

repo นี้ยังไม่ได้กำหนด license สำหรับโค้ดและโมเดล
