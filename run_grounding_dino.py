import cv2
import torch
from groundingdino.util.inference import load_model, load_image, predict, annotate

# Load model
model = load_model(
    "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py",
    "groundingdino_swint_ogc.pth"
)


# Load image

image_source, image = load_image("/home/exml_team001/sota_implementation/data/images/candles.jpg")
print(type(image))
# Text prompt (VERY important — descriptive works best)
TEXT_PROMPT = "girls"

# Run inference

def run(prompt):
    return predict(
        model=model,
        image=image,
        caption=prompt,
        box_threshold=0.35,
        text_threshold=0.20
    )

boxes_m, logits_m, phrases_m = run("candles")
# boxes_k, logits_k, phrases_k = run("orange car")

# boxes = torch.cat([boxes_m, boxes_k], dim=0)
# logits = torch.cat([logits_m, logits_k], dim=0)
# phrases = phrases_m + phrases_k

# Draw results
annotated_frame = annotate(
    image_source=image_source,
    boxes=boxes_m,
    logits=logits_m,
    phrases=phrases_m
)

cv2.imwrite("annotated_image.png", annotated_frame)