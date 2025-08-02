import os
import cv2
import time
import pickle
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from segment_anything import sam_model_registry
from patched_sam import PatchedMaskGenerator

# ------------------------
# 1. Image Resizing
# ------------------------
def resize_image(image_path, max_dim=720):
    """Load, convert to RGB, and resize image safely for SAM."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    h, w = image.shape[:2]
    scale = max_dim / max(h, w)
    if scale < 1:
        image = cv2.resize(image, (int(w * scale), int(h * scale)))

    return image

# ------------------------
# 2. SAM Mask Generation
# ------------------------
def run_mask_generation(image, sam_model, save_dir, points_per_side=16, pred_iou_thresh=0.8,
                        stability_score_thresh=0.9, min_mask_region_area=300):
    """Run SAM on an image, save outputs in save_dir, and return masks."""
    os.makedirs(save_dir, exist_ok=True)

    mask_generator = PatchedMaskGenerator(
        model=sam_model,
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_score_thresh,
        min_mask_region_area=min_mask_region_area,
    )

    # Generate masks
    start_time = time.time()
    masks = mask_generator.generate(image)
    elapsed = time.time() - start_time
    print(f"✅ Generated {len(masks)} masks in {elapsed:.2f}s for {save_dir}")

    # Save masks.pkl
    with open(os.path.join(save_dir, "masks.pkl"), "wb") as f:
        pickle.dump(masks, f)

    # Combined mask regions (white background)
    all_mask = np.zeros(image.shape[:2], dtype=bool)
    for m in masks:
        all_mask |= m["segmentation"]
    mask_only = np.ones_like(image) * 255
    mask_only = np.where(all_mask[..., None], image, mask_only)
    plt.imsave(os.path.join(save_dir, "mask_regions_only.png"), mask_only.astype(np.uint8))

    # Original image with red outlines
    outlined = image.copy()
    for m in masks:
        seg = m["segmentation"].astype(np.uint8)
        contours, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(outlined, contours, -1, (255, 0, 0), 2)
    plt.imsave(os.path.join(save_dir, "original_with_red_outlines.png"), outlined.astype(np.uint8))

    # Save run_info
    with open(os.path.join(save_dir, "run_info.txt"), "w") as f:
        f.write(f"Image Folder: {save_dir}\n")
        f.write(f"Parameters: ps{points_per_side}_iou{pred_iou_thresh}_stab{stability_score_thresh}_min{min_mask_region_area}\n")
        f.write(f"Number of masks: {len(masks)}\n")
        f.write(f"Run time: {elapsed:.2f} seconds\n")

    return masks

# ------------------------
# 3. Flatten Image
# ------------------------
def flatten_image(image, masks):
    """Flatten each mask region to its mean color."""
    flat = image.copy()
    for mask in masks:
        seg = mask["segmentation"].astype(bool)
        if seg.sum() > 0:
            mean_color = image[seg].reshape(-1, 3).mean(axis=0).astype(np.uint8)
            flat[seg] = mean_color
    return flat

# ------------------------
# 4. Overlay Masks (from flattened) onto Original
# ------------------------
def overlay_masks_on_original(original_image, masks, save_path):
    """Draw red outlines of masks over original image."""
    outlined = original_image.copy()
    for mask in masks:
        seg = mask["segmentation"].astype(np.uint8)
        contours, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(outlined, contours, -1, (255, 0, 0), 2)
    plt.imsave(save_path, outlined.astype(np.uint8))
    print(f"✅ Saved overlay: {save_path}")

# ------------------------
# 5. Full Pipeline
# ------------------------
def full_sam_pipeline(image_path, sam_model, output_root="sam_pipeline_runs"):
    # Create timestamped parent folder
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parent_dir = os.path.join(output_root, f"{timestamp}_{base_name}")
    os.makedirs(parent_dir, exist_ok=True)

    print("⏳ Loading image and resizing...")
    original_image = resize_image(image_path)
    print("✅ Image loaded and resized.")

    print("🔵 Running SAM on original image...")
    orig_dir = os.path.join(parent_dir, "original")
    masks_orig = run_mask_generation(original_image, sam_model, orig_dir)
    print("✅ Original SAM run complete.")

    print("🖌 Flattening image based on original masks...")
    flattened_image = flatten_image(original_image, masks_orig)
    print("✅ Image flattened.")

    print("🔴 Running SAM on flattened image...")
    flat_dir = os.path.join(parent_dir, "flattened")
    masks_flat = run_mask_generation(flattened_image, sam_model, flat_dir)
    print("✅ Flattened SAM run complete.")

    print("📐 Overlaying flattened masks onto original image...")
    overlay_path = os.path.join(parent_dir, "overlay_flattened_masks_on_original.png")
    overlay_masks_on_original(original_image, masks_flat, overlay_path)
    print("✅ Overlay created.")

    print(f"\n🎉 Pipeline complete! All outputs saved in: {parent_dir}")

