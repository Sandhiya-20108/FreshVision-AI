# 🍎 FreshVision AI

**AI-Based Food Freshness Estimation Using Image Feature Learning**

🌐 **Live Demo:** https://freshvision-ai.streamlit.app/

FreshVision AI is a full-stack Python + Streamlit + PyTorch web application that classifies fruit images as **Fresh** or **Rotten** using transfer learning with `MobileNetV2`, while optionally logging prediction history and deduplicated image files to **MongoDB Atlas**.

---

## Technologies Used

- **Frontend / Web App:** Streamlit (`1.68+`) with custom `.streamlit/config.toml` theming
- **Deep Learning:** PyTorch + Torchvision (`MobileNetV2` transfer learning)
- **Image Processing:** Pillow (`PIL`) + NumPy
- **Database:** MongoDB Atlas (`pymongo`, `gridfs.GridFS`, `python-dotenv`)

---

## Dataset Information

- **Source:** Kaggle Fresh and Rotten Fruit image dataset (`3,200` valid `JPEG:RGB` images across 8 fruits: Apple, Banana, Grape, Guava, Jujube, Orange, Pomegranate, Strawberry)
- **Stratified 80/20 Split** (seed `42`, created by `prepare_dataset.py`):
  - `dataset/train/fresh/` — `1,280` images
  - `dataset/train/rotten/` — `1,280` images
  - `dataset/val/fresh/` — `320` images
  - `dataset/val/rotten/` — `320` images

---

## Model Architecture & Evaluation

- **Backbone:** `MobileNetV2` pretrained on ImageNet (`MobileNet_V2_Weights.DEFAULT`), with the final classifier layer adapted to 2 classes (`fresh`, `rotten`).
- **Input Preprocessing:** Resized to `224 × 224` RGB and normalized with ImageNet mean/std.
- **Validation Performance (`640` validation images, 10 epochs on CPU):**
  - **Best Validation Accuracy:** `95.00%` (Epoch 10, `Val Loss: 0.1439`)
  - **Fresh:** Precision `0.9260`, Recall `0.9781`, F1 `0.9514` (`320` support)
  - **Rotten:** Precision `0.9768`, Recall `0.9219`, F1 `0.9486` (`320` support)

---

## Project Structure

```text
FreshVision-AI/
├── .streamlit/config.toml   # Custom FreshVision AI light theme
├── app.py                   # Streamlit web application & Prediction History UI
├── db_utils.py              # MongoDB Atlas prediction history & GridFS helpers
├── model_utils.py           # MobileNetV2 architecture, validation & inference
├── train.py                 # Transfer-learning training script
├── prepare_dataset.py       # Stratified 80/20 dataset splitter
├── upload_dataset.py        # Standalone GridFS dataset uploader
├── requirements.txt         # Required Python packages
├── .env.example             # Environment variable template (safe to commit)
├── .gitignore               # Excludes .env, venv/, dataset/, models/*.pth
├── models/                  # Saved checkpoint (freshvision_model.pth)
└── dataset/                 # Prepared train/val split
```

---

## Installation Instructions

1. Activate the project virtual environment:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
2. Install required dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

---

## Environment Configuration (MongoDB Atlas)

1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Fill in your MongoDB Atlas connection string in `.env` (never commit `.env` to version control; it is listed in `.gitignore`):
   ```ini
   MONGODB_URI=mongodb+srv://<username>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority
   MONGODB_DB=freshvision_ai
   MONGODB_COLLECTION=dataset_images
   MONGODB_HISTORY_COLLECTION=prediction_history
   ```

---

## Training Instructions

Run the training script on the prepared dataset:

```powershell
.\venv\Scripts\python.exe train.py --data-dir dataset --epochs 10 --batch-size 32 --lr 0.001
```

The checkpoint with the highest validation accuracy is saved to `models/freshvision_model.pth`.

---

## Application Startup Instructions

Start the Streamlit web application:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

---

## MongoDB Integration

- **Prediction History (`db_utils.py`):** When you click **Analyze Freshness** in `app.py`, the app records `filename`, `prediction` (`fresh` or `rotten`), `confidence_percent`, `probabilities`, `image_format`, `file_size_bytes`, `image_sha256`, `gridfs_id`, and `predicted_at` (UTC) into `freshvision_ai.prediction_history`, deduplicating uploaded image bytes in GridFS via SHA-256.
- **Graceful Fallback:** If MongoDB Atlas is temporarily unreachable, local model predictions continue working without interruption.
- **Bulk Dataset Upload (`upload_dataset.py`):** Standalone script to upload the 3,200 dataset images to `freshvision_ai.dataset_images` + GridFS when desired.

---

## Prediction Workflow

1. **Upload:** Drag and drop or browse a fruit/vegetable image (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, max `10 MB`).
2. **Validate:** `validate_and_load_image()` verifies file extension, size, and image integrity via Pillow.
3. **Analyze:** Clicking **Analyze Freshness** runs `MobileNetV2` inference and computes softmax probabilities.
4. **Display & Store:** The UI displays **Model Prediction: Fresh** or **Model Prediction: Rotten** with the real confidence percentage, saves the record to MongoDB Atlas, and updates the **Prediction History** table.
