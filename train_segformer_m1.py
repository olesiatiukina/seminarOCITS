"""
SegFormer-B0 fine-tuning on Pascal VOC 2012
Part 1: Full-image training
800 train images to match patch experiment (200 imgs × 4 patches = 800 samples)
Оптимизировано под MacBook Pro M1 (MPS / CPU)
"""

import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as T
from torchvision.datasets import VOCSegmentation
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import json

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
# DEVICE
# -----------------------
device = torch.device("cpu")
print("Device:", device)

# -----------------------
# TRANSFORMS
# -----------------------
image_transform = T.Compose([
    T.Resize((256, 256)),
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
# Part 1 — Full-image training
# 800 train + 200 val
# Matches patch experiment: 200 images × 4 patches = 800 training samples
# → fair comparison between full-image and patch-based training
# -----------------------
train_size = 800
val_size   = 200
rest_size  = len(dataset) - train_size - val_size

train_dataset, val_dataset, _ = random_split(
    dataset, [train_size, val_size, rest_size]
)

# -----------------------
# COLLATE FN
# -----------------------
def collate_fn(batch):
    images, masks = zip(*batch)
    encoded      = processor(images=list(images), return_tensors="pt")
    pixel_values = encoded["pixel_values"]                        # [B, 3, H, W]
    masks_tensor = torch.stack(list(masks)).squeeze(1).long()    # [B, H, W]
    return pixel_values, masks_tensor

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True,
                          num_workers=0, pin_memory=False, collate_fn=collate_fn)
val_loader   = DataLoader(val_dataset,   batch_size=2, shuffle=False,
                          num_workers=0, pin_memory=False, collate_fn=collate_fn)

print(f"Train images: {train_size} | Val images: {val_size}")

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
# Accumulate over entire val set (not averaged per batch)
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
# -----------------------
epochs = 5

train_losses = []
val_losses   = []
miou_scores  = []

for epoch in range(epochs):

    # -------- TRAIN --------
    model.train()
    train_loss = 0

    for images, masks in train_loader:
        images = images.to(device)
        masks  = masks.to(device)

        logits    = model(pixel_values=images).logits.contiguous()
        logits_up = F.interpolate(logits, size=(256, 256),
                                  mode="bilinear", align_corners=False).contiguous()

        loss = loss_fn(logits_up, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    scheduler.step()
    avg_train_loss = train_loss / len(train_loader)

    # -------- VALIDATION --------
    model.eval()
    val_loss        = 0
    all_preds_list  = []
    all_target_list = []

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks  = masks.to(device)

            logits    = model(pixel_values=images).logits.contiguous()
            logits_up = F.interpolate(logits, size=(256, 256),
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
    "mode": "full_image",
    "train_size": train_size,
    "val_size": val_size,
    "epochs": epochs,
    "train_losses": train_losses,
    "val_losses": val_losses,
    "miou_scores": miou_scores,
    "final_miou": round(avg_miou, 4),
    "per_class_iou": {k: (round(v, 4) if v is not None else None)
                      for k, v in per_class_iou.items()}
}

with open("results_segformer_full.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nResults saved → results_segformer_full.json")

# -----------------------
# PLOT 1: Loss Curve
# -----------------------
plt.figure(figsize=(8, 4))
plt.plot(range(1, epochs+1), train_losses, marker="o", label="Train Loss")
plt.plot(range(1, epochs+1), val_losses,   marker="o", label="Val Loss")
plt.title("SegFormer-B0 — Training Curve (full-image)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig("segformer_loss_curve.png", dpi=150)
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
ax.set_title("SegFormer-B0 — Per-class IoU (full-image training, 800 images)")
ax.set_xlabel("Class")
ax.set_ylabel("IoU")
ax.set_ylim(0, 1)
plt.xticks(rotation=45, ha="right")
ax.legend()
plt.tight_layout()
plt.savefig("segformer_per_class_iou.png", dpi=150)
plt.show()

# -----------------------
# PLOT 3: Qualitative examples
# -----------------------
model.eval()
images_vis, masks_vis = next(iter(val_loader))
images_vis = images_vis.to(device)
masks_vis  = masks_vis.to(device)

with torch.no_grad():
    logits_vis    = model(pixel_values=images_vis).logits.contiguous()
    logits_vis_up = F.interpolate(logits_vis, size=(256, 256),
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

    plt.suptitle(f"SegFormer-B0 — Sample {i+1} (full-image)", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"segformer_sample_{i+1}.png", dpi=150, bbox_inches="tight")
    plt.show()

print("Done. Saved: results_segformer_full.json, segformer_loss_curve.png, segformer_per_class_iou.png, segformer_sample_1/2/3.png")
