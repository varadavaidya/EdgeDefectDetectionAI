# Edge AI Quality Control with TensorFlow

This project demonstrates a simple **quality control (QC) system** using **transfer learning** with MobileNetV2.  
It classifies objects (example: fruits) into **good** or **defective** and can run on a **Raspberry Pi** using **TensorFlow Lite (TFLite)**.

---

## Project Structure
```
edge-qc-tf/
│── dataset/              
│   ├── train/            
│   │   ├── good/         
│   │   └── defective/    
│   └── val/              
│       ├── good/         
│       └── defective/    
│── train_tf.py           # Train model
│── export_tflite.py      # Convert model to TFLite
│── inference_pi_tf.py    # Real-time inference on Raspberry Pi
│── requirements.txt      # Dependencies
│── README.md             # Documentation
```

---

## Setup

1. Clone this repository
```bash
git clone <your-repo-url>
cd edge-qc-tf
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Prepare dataset  
Place your training and validation images in the `dataset/` folder as:
```
dataset/train/good/
dataset/train/defective/
dataset/val/good/
dataset/val/defective/
```

---

## Training

Run training on your PC or laptop:
```bash
python train_tf.py
```

This creates a Keras model file:
```
qc_model_tf.h5
```

---

## Export to TensorFlow Lite

Convert the trained model for Raspberry Pi:
```bash
python export_tflite.py
```

This creates:
```
qc_model_tf.tflite
```

---

## Deploy on Raspberry Pi

1. Copy the `.tflite` file to your Raspberry Pi
```bash
scp qc_model_tf.tflite pi@<RaspberryPi_IP>:/home/pi/
```

2. Install dependencies on Raspberry Pi
```bash
pip install tensorflow-lite opencv-python Pillow
```

3. Run real-time QC detection with webcam
```bash
python3 inference_pi_tf.py
```

Press `q` to exit.

---

## Notes
- Classes are fixed as **good** and **defective**. You can replace with any objects (bottles, cups, packages).
- For faster inference, always use the `.tflite` model on Raspberry Pi.
- If you need more accuracy, collect more training images.
