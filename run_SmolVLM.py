import torch
from transformers import AutoModelForVision2Seq, SmolVLMProcessor
from PIL import Image

model_id = "HuggingFaceTB/SmolVLM-Instruct"

# Load processor + model
processor = SmolVLMProcessor.from_pretrained(model_id)
model = AutoModelForVision2Seq.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
).to("cuda" if torch.cuda.is_available() else "cpu")

# Load an image from local disk
image = Image.open("/home/exml_team001/sota_implementation/data/images/lines.png").convert("RGB")

# Build a prompt with the image and question
# Here we ask the model to describe the image
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": "How many bl lines are there in this image?"}
        ],
    }
]

# Apply chat template + prepare inputs
prompt = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
)

# Tokenize and add image tensors
inputs = processor(
    text=prompt,
    images=[image],
    return_tensors="pt"
)

# Move tensors to model device
device = next(model.parameters()).device
inputs = {k: v.to(device) for k, v in inputs.items()}

# Generate output text
output_ids = model.generate(
    **inputs,
    max_new_tokens=128,
)

# Decode the generated text
generated_texts = processor.batch_decode(
    output_ids,
    skip_special_tokens=True
)

print(generated_texts[0])
