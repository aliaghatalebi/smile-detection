from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from smile_detection.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from smile_detection.evaluation.evaluate import load_checkpoint
from smile_detection.evaluation.gradcam import GradCAM

class SmilePredictor:
    def __init__(self, checkpoint_path: Path, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        self.model, self.ckpt = load_checkpoint(checkpoint_path, self.device)
        self.model.to(self.device)
        self.model.eval()
        
        for module in self.model.modules():
            if hasattr(module, 'inplace') and module.inplace:
                module.inplace = False

        self.threshold = 0.65
        size = self.ckpt["config"]["data"]["image_size"]
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

        target_layer = None
        if hasattr(self.model, 'blocks') and len(self.model.blocks) > 0:
            target_layer = self.model.blocks[-1]
        elif hasattr(self.model, 'layer4'):
            target_layer = self.model.layer4[-1]
        else:
            for module in self.model.modules():
                if isinstance(module, nn.Conv2d):
                    target_layer = module
                    
        self.gradcam = GradCAM(self.model, target_layer) if target_layer else None

    @torch.no_grad()
    def predict(self, face_bgr: np.ndarray) -> tuple[bool, float]:
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        logit = self.model(tensor).squeeze()
        prob = torch.sigmoid(logit).item()
        return prob >= self.threshold, prob

    def predict_with_cam(self, face_bgr: np.ndarray) -> tuple[bool, float, np.ndarray]:
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        
        logit = self.model(tensor).squeeze()
        prob = torch.sigmoid(logit).item()
        
        cam_image = self.gradcam.generate(tensor, face_bgr)
        return prob >= self.threshold, prob, cam_image