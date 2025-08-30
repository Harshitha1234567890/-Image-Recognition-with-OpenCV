from ultralytics import YOLO
import cv2
from tkinter import filedialog, Tk
import os

# Hide main Tkinter window
root = Tk()
root.withdraw()

# Ask user to select an image
file_path = filedialog.askopenfilename(
    title="Select an Image",
    filetypes=[("Image files", "*.jpg *.jpeg *.png")]
)

# Check if a file was selected
if not file_path:
    print("❌ No image selected.")
    exit()

# Load YOLOv8 model
model = YOLO('yolov8n.pt')  # 'yolov8n' = nano version (fast + light)

# Detect objects in the image
results = model(file_path)

# Show image with detected objects (opens a pop-up)
results[0].show()

# Save the output image
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "detected_output.jpg")
results[0].save(filename=output_path)

print(f"\n✅ Object detection done!\n📁 Output saved to: {output_path}")
