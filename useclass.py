import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

class Segmenter:
    def __init__(self, model_id="IDEA-Research/grounding-dino-tiny", device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
        self.model.eval()  # Set model to evaluation mode

    def detect_features(self, features_list, image, box_threshold=0.4, text_threshold=0.3):
        if isinstance(image, np.ndarray):
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(image_rgb)
        elif isinstance(image, Image.Image):
            pil_img = image
        else:
            raise ValueError("Image incorrect format. Expected numpy array or PIL Image.")

        features = ".".join([f.lower() for f in features_list]) + "."

        inputs = self.processor(images=pil_img, text=features, return_tensors="pt").to(self.device)

        with torch.inference_mode():
            outputs = self.model(**inputs)
            target_sizes = [pil_img.size[::-1] (H, W)] # PIL size is (W, H), target_sizes expects (H, W)

            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=target_sizes
            )
        return results

    def create_mask(self, dino_results, img_shape):
        # Assuming single image batch, access index 0
        res = dino_results[0]
        features_boxes = {
            label: [int(x) for x in box.tolist()]
            for label, box in zip(res['labels'], res['boxes'])
        }

        mask = np.zeros(img_shape[:2], dtype=np.uint8)
        h, w = img_shape[:2]

        for k, box in features_boxes.items():
            ymin, xmin, ymax, xmax = box[1], box[0], box[3], box[2]
            
            # Apply custom padding safely with clipping
            if k == "eyes":
                ymin = max(0, ymin - 5)
                xmin = max(0, xmin - 30)
            elif k == "lips":
                ymin = max(0, ymin - 30)
                xmin = max(0, xmin - 5)
            
            ymax = min(h, ymax)
            xmax = min(w, xmax)

            mask[ymin:ymax, xmin:xmax] = 255

        return mask
