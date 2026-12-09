import cv2
import numpy as np
import torch
import torch.nn.functional as F

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):        # استفاده از clone() برای جلوگیری از تداخل با عملیات in-place در مدل‌هایی مثل MobileNet
        self.activations = output.clone()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].clone()

    def generate(self, input_tensor, original_image):
        self.model.zero_grad()
        output = self.model(input_tensor)
        score = torch.sigmoid(output).squeeze()
        
        target = 1 if score > 0.5 else 0
        
        if target == 1:
            output.backward(retain_graph=True)
        else:
            (-output).backward(retain_graph=True)

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze()
        cam = F.relu(cam).cpu().detach().numpy()
        
        cam = cam - np.min(cam)
        cam = cam / (np.max(cam) + 1e-8)
        
        cam = cv2.resize(cam, (original_image.shape[1], original_image.shape[0]))
        
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        
        result = cv2.addWeighted(original_image, 0.5, heatmap, 0.5, 0)
        return result