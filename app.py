import os
import cv2
import torch
import numpy as np
import base64
from flask import Flask, request, jsonify, render_template
from segment_anything.utils.transforms import ResizeLongestSide
from box import Box

from model import Model
from sam_lora import LoRA_Sam


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, 'templates')

app = Flask(__name__, template_folder=TEMPLATE_DIR)

CHECKPOINT_PATH = "./output/benchmark/COCO/save/COCO-box-last-ckpt.pth"
BASE_SAM_DIR = "./checkpoints/"
MODEL_TYPE = "vit_b"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class GlobalState:
    def __init__(self):
        self.model = None
        self.transform = ResizeLongestSide(1024)
        self.image_embeddings = None
        self.original_size = None

state = GlobalState()


def init_model():
    print(f"Loading WeSAM Model on {DEVICE}...")
    cfg = Box({
        "model": {
            "type": MODEL_TYPE,
            "checkpoint": BASE_SAM_DIR,
            "freeze": {"image_encoder": True, "prompt_encoder": True, "mask_decoder": True}
        }
    })
    
    model = Model(cfg)
    try:
        model.setup()
    except Exception as e:
        print(f"Error loading base model: {e}")
        return None

    LoRA_Sam(model.model, 4) 
    model.to(DEVICE)

    if os.path.exists(CHECKPOINT_PATH):
        print(f"Loading LoRA weights from: {CHECKPOINT_PATH}")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        state_dict = ckpt["model"] if "model" in ckpt else ckpt
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        return model
    else:
        print(f"LoRA Checkpoint not found at {CHECKPOINT_PATH}")
        return None


state.model = init_model()

def prepare_image(image_rgb, transform, device):
    input_image = transform.apply_image(image_rgb)
    input_image_torch = torch.as_tensor(input_image, device=device)
    input_image_torch = input_image_torch.permute(2, 0, 1).contiguous()[None, :, :, :]
    
    pixel_mean = torch.tensor([123.675, 116.28, 103.53], device=device).view(-1, 1, 1)
    pixel_std = torch.tensor([58.395, 57.12, 57.375], device=device).view(-1, 1, 1)

    input_image_torch = (input_image_torch - pixel_mean) / pixel_std
    
    h, w = input_image_torch.shape[-2:]
    padh, padw = 1024 - h, 1024 - w
    input_image_torch = torch.nn.functional.pad(input_image_torch, (0, padw, 0, padh))
    return input_image_torch

def mask_to_base64(mask_np):
    h, w = mask_np.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[mask_np > 0] = [30, 144, 255, 150] 
    
    success, buffer = cv2.imencode('.png', rgba)
    if not success: return None
    return base64.b64encode(buffer).decode('utf-8')


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload_image', methods=['POST'])
def upload_image():
    if 'image' not in request.files:
        return jsonify({"error": "No file"}), 400
    
    if state.model is None:
        return jsonify({"error": "Model not loaded"}), 500

    file = request.files['image']
    np_img = np.frombuffer(file.read(), np.uint8)
    image = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    state.original_size = image.shape[:2]
    
    input_tensor = prepare_image(image, state.transform, DEVICE)
    with torch.no_grad():
        state.image_embeddings = state.model.encode(input_tensor)
    
    return jsonify({"status": "success", "msg": "Ready to segment"})

@app.route('/predict_click', methods=['POST'])
def predict_click():
    if state.image_embeddings is None:
        return jsonify({"error": "Upload image first"}), 400
    
    data = request.json
    x, y = data.get('x'), data.get('y')
    
    point_coords = np.array([[x, y]])
    point_labels = np.array([1])
    
    point_coords = state.transform.apply_coords(point_coords, state.original_size)
    coords_torch = torch.as_tensor(point_coords, dtype=torch.float, device=DEVICE).unsqueeze(0)
    labels_torch = torch.as_tensor(point_labels, dtype=torch.int, device=DEVICE).unsqueeze(0)
    
    with torch.no_grad():
        pred_masks, _, _ = state.model.decode([(coords_torch, labels_torch)], state.image_embeddings)
        mask = pred_masks[0]
    
    h, w = state.original_size
    input_h, input_w = state.transform.get_preprocess_shape(h, w, 1024)
    
    mask = mask[:, :input_h, :input_w]
    mask = torch.nn.functional.interpolate(
        mask.unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False
    ).squeeze()
    
    binary_mask = (mask > 0.0).cpu().numpy().astype(np.uint8)
    mask_b64 = mask_to_base64(binary_mask)
    
    return jsonify({"mask": mask_b64})

if __name__ == '__main__':
    if not os.path.exists(TEMPLATE_DIR):
        os.makedirs(TEMPLATE_DIR)
    app.run(host='0.0.0.0', port=5000, debug=False)