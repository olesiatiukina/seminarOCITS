"""
SegFormer-B0 fine-tuning on Pascal VOC 2012
Part 2: Patch-based training
200 base images × 4 patches (128×128) = 800 training samples
Matches full-image experiment (800 full images) for fair comparison
Validation: 200 full images — same as Part 1
Оптимизировано под MacBook Pro M1 (CPU / MPS)
"""

import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, Dataset
import torchvision.transforms as T
from torchvision.datasets import VOCSegmentation
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import json
import random

# -----------------------
# PASCAL VOC 21 CLASSES
# -----------------------
VOC_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

VOC_COLORMAP = [
    [0,0,0],[128,0,0],[0,128,0],[128,128,0],[0,0,128],
    [128,0,128],[0,128,128],[128,128,128],[64,0,0],[192,0,0],
    [64,128,0],[192,128,0],[64,0,128],[192,0,128],[64,128,128],
    [192,128,128],[0,64,0],[128,64,0],[0,192,0],[128,192,0],
    [0,64,128]
]

def decode_segmap(mask_tensor):
    """Convert class index mask [H,W] → RGB image [H,W,3]"""
    mask = mask_tensor.numpy()
    rgb  = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for cls_idx, color in enumerate(VOC_COLORMAP):
        rgb[mask == cls_idx] = color
    return rgb

# -----------------------
# PATCH DATASET
# Wraps a base dataset (with pre-applied transforms) and returns
# random crops. SegFormer processor is applied in collate_fn,
# so base transforms return PIL images for the image and a tensor
# for the mask — we convert both to tensors here for slicing.
#
# 200 images × 4 patches = 800 training samples
# matches full-image experiment (800 full images)
# -----------------------
class PatchDataset(Dataset):
    def __init__(self, base_dataset, patch_size=128, patches_per_image=4):
        self.base              = base_dataset
        self.patch_size        = patch_size
        self.patches_per_image = patches_per_image

    def __len__(self):
        return len(self.base) * self.patches_per_image

    def __getitem__(self, idx):
        base_idx    = idx // self.patches_per_image
        image, mask = self.base[base_idx]
        # image: PIL Image (after base image_transform)
        # mask:  [1, H, W] LongTensor (after base target_transform)

        # Convert PIL → tensor for slicing
        image_t = T.ToTensor()(image)          # [3, H, W]  float32
        _, H, W = image_t.shape
        ph = pw = self.patch_size

        top  = random.randint(0, H - ph)
        left = random.randint(0, W - pw)

        image_patch = image_t[:, top:top+ph, left:left+pw]   # [3, ph, pw]
        mask_patch  = mask[:, top:top+ph, left:left+pw]       # [1, ph, pw]

        # Convert patch tensor back to PIL so SegformerImageProcessor
        # can handle it the same way as full images in collate_fn
        image_patch_pil = T.ToPILImage()(image_patch)

        return image_patch_pil, mask_patch

# -----------------------
# DEVICE
# cpu is safer for MPS + SegFormer backward; switch to mps if stable
# -----------------------
device = torch.device("cpu")
print("Device:", device)

# -----------------------
# TRANSFORMS (base — applied before patch crop)
# image_transform: resize to 256 for consistent crop size, keep as PIL
# target_transform: resize + to tensor
# -----------------------
image_transform = T.Compose([
    T.Resize((256, 256)),
    # NOTE: do NOT call ToTensor here — PatchDataset.__getitem__ does it
    # so we can still pass PIL to SegformerImageProcessor in collate_fn
])

target_transform = T.Compose([
    T.Resize((256, 256), interpolation=T.InterpolationMode.NEAREST),
    T.PILToTensor()
])

# -----------------------
# PROCESSOR
# -----------------------
processor = SegformerImageProcessor.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512"
)

# -----------------------
# DATASET
# -----------------------
dataset = VOCSegmentation(
    root="./venv/data",
    year="2012",
    image_set="train",
    download=False,
    transform=image_transform,
    target_transform=target_transform
)

# -----------------------
# SPLIT
# Part 2 — Patch-based training
# 200 base images × 4 patches = 800 training samples
# matches full-image experiment (800 full images)
# Validation: 200 full images — same as Part 1 for fair comparison
# -----------------------
train_base_size = 200
val_size        = 200
rest_size       = len(dataset) - train_base_size - val_size

train_base, val_dataset, _ = random_split(
    dataset, [train_base_size, val_size, rest_size]
)

# Patch wrapper — only for train
train_dataset = PatchDataset(train_base, patch_size=128, patches_per_image=4)

print(f"Train patches: {len(train_dataset)} (200 imgs × 4) | Val images: {val_size}")
print(f"Patch size: 128×128  |  Full image was: 256×256")

# -----------------------
# COLLATE FUNCTIONS
# train: patch PIL images → processor → pixel_values + mask tensor
# val:   full PIL images  → processor → pixel_values + mask tensor
# -----------------------
PATCH_SIZE = 128
FULL_SIZE  = 256

def collate_fn_train(batch):
    """Patches: PIL images of size 128×128"""
    images, masks = zip(*batch)
    encoded      = processor(images=list(images), return_tensors="pt")
    pixel_values = encoded["pixel_values"]                           # [B, 3, H', W']
    masks_tensor = torch.stack(list(masks)).squeeze(1).long()        # [B, 128, 128]
    return pixel_values, masks_tensor

def collate_fn_val(batch):
    """Full images: PIL images of size 256×256"""
    images, masks = zip(*batch)
    encoded      = processor(images=list(images), return_tensors="pt")
    pixel_values = encoded["pixel_values"]
    masks_tensor = torch.stack(list(masks)).squeeze(1).long()
    return pixel_values, masks_tensor

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True,
                          num_workers=0, pin_memory=False,
                          collate_fn=collate_fn_train)

val_loader   = DataLoader(val_dataset, batch_size=2, shuffle=False,
                          num_workers=0, pin_memory=False,
                          collate_fn=collate_fn_val)

# -----------------------
# MODEL
# -----------------------
model = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512",
    num_labels=21,
    ignore_mismatched_sizes=True,
).to(device)

print(f"SegFormer-B0 | params: {sum(p.numel() for p in model.parameters()):,}")

# -----------------------
# LOSS / OPTIMIZER
# ignore_index=255 — correct handling of unlabeled VOC pixels
# -----------------------
loss_fn = nn.CrossEntropyLoss(ignore_index=255)

optimizer = torch.optim.AdamW([
    {"params": model.segformer.parameters(),   "lr": 6e-5},
    {"params": model.decode_head.parameters(), "lr": 6e-4},
], weight_decay=0.01)

scheduler = torch.optim.lr_scheduler.PolynomialLR(
    optimizer, total_iters=5, power=0.9
)

# -----------------------
# METRICS: per-class IoU
# Accumulated over the entire val set (not averaged per batch)
# -----------------------
def compute_per_class_iou(all_preds, all_targets, num_classes=21, ignore_index=255):
    valid   = all_targets != ignore_index
    preds   = all_preds[valid]
    targets = all_targets[valid]

    per_class = {}
    for cls in range(num_classes):
        p = preds == cls
        t = targets == cls
        intersection = (p & t).sum().item()
        union        = (p | t).sum().item()
        per_class[VOC_CLASSES[cls]] = (intersection / union) if union > 0 else None

    present = [v for v in per_class.values() if v is not None]
    miou    = np.mean(present) if present else 0.0
    return per_class, miou

# -----------------------
# TRAINING
# Train on patches (128×128), validate on full images (256×256)
# -----------------------
epochs = 5

train_losses = []
val_losses   = []
miou_scores  = []

for epoch in range(epochs):

    # -------- TRAIN (patches) --------
    model.train()
    train_loss = 0

    for images, masks in train_loader:
        images = images.to(device)
        masks  = masks.to(device)

        # logits: [B, 21, H/4, W/4]  (SegFormer outputs at 1/4 resolution)
        logits = model(pixel_values=images).logits.contiguous()

        # Upsample to patch size (128)
        logits_up = F.interpolate(logits, size=(PATCH_SIZE, PATCH_SIZE),
                                  mode="bilinear", align_corners=False).contiguous()

        loss = loss_fn(logits_up, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    scheduler.step()
    avg_train_loss = train_loss / len(train_loader)

    # -------- VALIDATION (full images 256×256) --------
    model.eval()
    val_loss        = 0
    all_preds_list  = []
    all_target_list = []

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks  = masks.to(device)

            logits    = model(pixel_values=images).logits.contiguous()
            logits_up = F.interpolate(logits, size=(FULL_SIZE, FULL_SIZE),
                                      mode="bilinear", align_corners=False).contiguous()

            loss = loss_fn(logits_up, masks)
            val_loss += loss.item()

            preds_class = torch.argmax(logits_up, dim=1)
            all_preds_list.append(preds_class.cpu().reshape(-1))
            all_target_list.append(masks.cpu().reshape(-1))

    all_preds   = torch.cat(all_preds_list)
    all_targets = torch.cat(all_target_list)

    per_class_iou, avg_miou = compute_per_class_iou(all_preds, all_targets)
    avg_val_loss = val_loss / len(val_loader)

    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)
    miou_scores.append(avg_miou)

    print(f"\nEpoch {epoch+1}/{epochs}")
    print(f"Train Loss: {avg_train_loss:.4f}")
    print(f"Val Loss:   {avg_val_loss:.4f}")
    print(f"mIoU:       {avg_miou:.4f}")
    print("-" * 40)

# Final per-class IoU
print("\nPer-class IoU (final epoch):")
for cls_name, iou in per_class_iou.items():
    print(f"  {cls_name:15s}: {iou:.4f}" if iou is not None else f"  {cls_name:15s}: N/A")

# -----------------------
# SAVE RESULTS → JSON
# -----------------------
results = {
    "model": "SegFormer-B0",
    "mode": "patch_based",
    "train_base_images": train_base_size,
    "patches_per_image": 4,
    "patch_size": PATCH_SIZE,
    "val_size": val_size,
    "epochs": epochs,
    "train_losses": train_losses,
    "val_losses": val_losses,
    "miou_scores": miou_scores,
    "final_miou": round(avg_miou, 4),
    "per_class_iou": {k: (round(v, 4) if v is not None else None)
                      for k, v in per_class_iou.items()}
}

with open("results_segformer_patch.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nResults saved → results_segformer_patch.json")

# -----------------------
# PLOT 1: Loss Curve
# -----------------------
plt.figure(figsize=(8, 4))
plt.plot(range(1, epochs+1), train_losses, marker="o", label="Train Loss")
plt.plot(range(1, epochs+1), val_losses,   marker="o", label="Val Loss")
plt.title("SegFormer-B0 — Training Curve (patch-based, 128×128)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig("segformer_patch_loss_curve.png", dpi=150)
plt.show()

# -----------------------
# PLOT 2: Per-class IoU bar chart
# -----------------------
cls_names = [k for k, v in per_class_iou.items() if v is not None]
cls_ious  = [per_class_iou[k] for k in cls_names]

fig, ax = plt.subplots(figsize=(14, 5))
ax.bar(cls_names, cls_ious, color=[
    "#%02x%02x%02x" % tuple(VOC_COLORMAP[VOC_CLASSES.index(c)])
    if VOC_CLASSES.index(c) > 0 else "#444444"
    for c in cls_names
])
ax.axhline(avg_miou, color="red", linestyle="--", label=f"mIoU = {avg_miou:.3f}")
ax.set_title("SegFormer-B0 — Per-class IoU (patch-based, 128×128)")
ax.set_xlabel("Class")
ax.set_ylabel("IoU")
ax.set_ylim(0, 1)
plt.xticks(rotation=45, ha="right")
ax.legend()
plt.tight_layout()
plt.savefig("segformer_patch_per_class_iou.png", dpi=150)
plt.show()

# -----------------------
# PLOT 3: Qualitative examples (evaluated on full images)
# -----------------------
model.eval()
images_vis, masks_vis = next(iter(val_loader))
images_vis = images_vis.to(device)
masks_vis  = masks_vis.to(device)

with torch.no_grad():
    logits_vis    = model(pixel_values=images_vis).logits.contiguous()
    logits_vis_up = F.interpolate(logits_vis, size=(FULL_SIZE, FULL_SIZE),
                                  mode="bilinear", align_corners=False).contiguous()
    preds_vis     = torch.argmax(logits_vis_up, dim=1)

images_vis = images_vis.cpu()
masks_vis  = masks_vis.cpu()
preds_vis  = preds_vis.cpu()

for i in range(min(3, len(images_vis))):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    img = images_vis[i].permute(1, 2, 0)
    img = img * torch.tensor([0.229, 0.224, 0.225]) + torch.tensor([0.485, 0.456, 0.406])
    img = img.clamp(0, 1)
    axes[0].imshow(img)
    axes[0].set_title("Image")
    axes[0].axis("off")

    gt_mask = masks_vis[i].squeeze()
    axes[1].imshow(decode_segmap(gt_mask))
    axes[1].set_title("Ground Truth")
    axes[1].axis("off")

    axes[2].imshow(decode_segmap(preds_vis[i]))
    axes[2].set_title("Prediction")
    axes[2].axis("off")

    present_cls = set(gt_mask.numpy().flatten().tolist()) | \
                  set(preds_vis[i].numpy().flatten().tolist())
    present_cls.discard(255)
    patches = [
        mpatches.Patch(
            color=[c/255 for c in VOC_COLORMAP[c_idx]],
            label=VOC_CLASSES[c_idx]
        )
        for c_idx in sorted(present_cls) if c_idx < 21
    ]
    fig.legend(handles=patches, loc="lower center", ncol=7,
               fontsize=8, title="Classes", bbox_to_anchor=(0.5, -0.05))

    plt.suptitle(f"SegFormer-B0 — Sample {i+1} (patch-based training)", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"segformer_patch_sample_{i+1}.png", dpi=150, bbox_inches="tight")
    plt.show()

print("Done. Saved: results_segformer_patch.json, segformer_patch_loss_curve.png, "
      "segformer_patch_per_class_iou.png, segformer_patch_sample_1/2/3.png")
