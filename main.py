from sam_pipeline import full_sam_pipeline
from segment_anything import sam_model_registry

print("⏳ Loading model...")
sam = sam_model_registry["vit_b"](checkpoint="models/sam_vit_b_01ec64.pth")
print("✅ Model loaded.")

print("🚀 Starting pipeline...")
full_sam_pipeline("images/map6.png", sam)
