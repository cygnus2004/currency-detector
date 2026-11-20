# Models Directory

Place your trained YOLOv8n / YOLOv11n ONNX model here with the filename `best.onnx`.

## Expected Model Specifications
- Format: ONNX (opset 12 or higher)
- Input: `images` tensor of shape `[1, 3, 640, 640]`, normalized `float32` [0.0, 1.0], RGB channel order.
- Output: `output0` tensor of shape `[1, 10, 8400]` or `[1, 8400, 10]` containing `[cx, cy, w, h, p_10, p_20, p_50, p_100, p_200, p_500]`.
- Classes: 6 Indian Rupee Mahatma Gandhi New Series denominations:
  0: "10"
  1: "20"
  2: "50"
  3: "100"
  4: "200"
  5: "500"

Refer to `../TRAINING.md` for complete dataset curation, training, and ONNX export instructions.
