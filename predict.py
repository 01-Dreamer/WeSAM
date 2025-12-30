import os
import torch
import cv2
import numpy as np
from box import Box
from segment_anything.utils.transforms import ResizeLongestSide

from model import Model
from sam_lora import LoRA_Sam

# 基本配置
IMG_PATH = "./test.jpg"
CKPT_PATH = "./output/benchmark/COCO/save/COCO-box-last-ckpt.pth"
BASE_DIR = "./checkpoints/"
OUTPUT_PATH = "./result.jpg"
MODEL_TYPE = "vit_b"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def prepare_image(image, transform, device):
    input_image = transform.apply_image(image)
    input_image_torch = torch.as_tensor(input_image, device=device)
    input_image_torch = input_image_torch.permute(2, 0, 1).contiguous()[None, :, :, :]
    
    pixel_mean = torch.tensor([123.675, 116.28, 103.53], device=device).view(-1, 1, 1)
    pixel_std = torch.tensor([58.395, 57.12, 57.375], device=device).view(-1, 1, 1)

    input_image_torch = (input_image_torch - pixel_mean) / pixel_std
    
    h, w = input_image_torch.shape[-2:]
    padh, padw = 1024 - h, 1024 - w
    input_image_torch = torch.nn.functional.pad(input_image_torch, (0, padw, 0, padh))
    return input_image_torch

def main():
    print(f"Running inference on {DEVICE}...")
    print(f"Image: {IMG_PATH}")
    print(f"Checkpoint: {CKPT_PATH}")

    cfg = Box({
        "model": {
            "type": MODEL_TYPE,
            "checkpoint": BASE_DIR,
            "freeze": {"image_encoder": True, "prompt_encoder": True, "mask_decoder": True}
        }
    })

    model = Model(cfg)
    try:
        model.setup()
    except FileNotFoundError:
        print(f"Error: Base SAM weight not found in {BASE_DIR}")
        return
    
    LoRA_Sam(model.model, 4)
    model.to(DEVICE)
    
    if os.path.exists(CKPT_PATH):
        ckpt_data = torch.load(CKPT_PATH, map_location=DEVICE)
        state_dict = ckpt_data["model"] if "model" in ckpt_data else ckpt_data
        model.load_state_dict(state_dict, strict=False)
        model.eval()
    else:
        print(f"Error: Checkpoint not found at {CKPT_PATH}")
        return

    image = cv2.imread(IMG_PATH)
    if image is None:
        raise ValueError(f"Could not load image: {IMG_PATH}")
    original_size = image.shape[:2]
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    transform = ResizeLongestSide(1024)
    input_tensor = prepare_image(image_rgb, transform, DEVICE)

    h_orig, w_orig = original_size
    center_x, center_y = w_orig // 2, h_orig // 2
    print(f"Using Center Point Prompt: ({center_x}, {center_y})")

    coords = np.array([[center_x, center_y]])
    coords = transform.apply_coords(coords, (h_orig, w_orig))
    
    coords_torch = torch.as_tensor(coords, dtype=torch.float, device=DEVICE).unsqueeze(0) # (1, 1, 2)
    labels_torch = torch.as_tensor(np.array([1]), dtype=torch.int, device=DEVICE).unsqueeze(0) # (1, 1)
    
    prompt = (coords_torch, labels_torch)

    with torch.no_grad():
        image_embeddings = model.encode(input_tensor)
        pred_masks_list, ious_list, _ = model.decode([prompt], image_embeddings)
        pred_mask = pred_masks_list[0]
        iou_score = ious_list[0]

    iou_val = iou_score.item() if isinstance(iou_score, torch.Tensor) else iou_score
    print(f"Predicted IoU Score: {iou_val:.4f}")

    input_h, input_w = transform.get_preprocess_shape(h_orig, w_orig, 1024)
    pred_mask = pred_mask[:, :input_h, :input_w]
    
    pred_mask = torch.nn.functional.interpolate(
        pred_mask.unsqueeze(0), size=original_size, mode='bilinear', align_corners=False
    ).squeeze()

    binary_mask = (pred_mask > 0.0).cpu().numpy().astype(np.uint8) * 255

    colored_mask = np.zeros_like(image)
    colored_mask[:, :, 1] = binary_mask
    
    alpha = 0.5
    mask_indices = binary_mask > 0
    overlay = image.copy()
    overlay[mask_indices] = cv2.addWeighted(image[mask_indices], 1 - alpha, colored_mask[mask_indices], alpha, 0)
    
    cv2.putText(overlay, f"IoU: {iou_val:.3f}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    cv2.circle(overlay, (center_x, center_y), 10, (0, 255, 255), -1)

    cv2.imwrite(OUTPUT_PATH, overlay)
    print(f"Prediction saved to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()