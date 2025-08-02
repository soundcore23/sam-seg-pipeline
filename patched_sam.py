import numpy as np
import torch
from segment_anything import SamAutomaticMaskGenerator

class PatchedMaskGenerator(SamAutomaticMaskGenerator):
    def _set_image(self, image: np.ndarray):
        if not isinstance(image, np.ndarray):
            raise TypeError("Input must be a NumPy array.")
        if image.dtype != np.uint8:
            raise TypeError("Expected image of dtype uint8")
        if image.shape[2] != 3:
            raise ValueError("Expected image with 3 channels (RGB)")

        # ✅ Direct tensor creation (no dtype inference)
        input_image_torch = torch.tensor(image, dtype=torch.uint8, device=self.device)
        input_image_torch = input_image_torch.permute(2, 0, 1).contiguous()[None, :, :, :]

        self.set_torch_image(input_image_torch, image.shape[:2])
