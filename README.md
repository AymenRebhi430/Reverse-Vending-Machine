# ♻️ ReviveMate — AI-Powered Reverse Vending Machine

> *Recycle, Revive, Repeat.*

ReviveMate is a computer-vision pipeline for a **reverse vending machine**: a kiosk that accepts empty plastic bottles and aluminium cans and rewards users for recycling them. A camera image of each deposited item is analysed to find out **what** the item is, **whether it is damaged**, **which brand** it belongs to and **what volume** it holds, so the machine can validate the deposit and compute the reward.

All models are exported to **TensorFlow Lite** so they can run on embedded hardware such as a Raspberry Pi.

---

## Table of Contents

- [How It Works](#how-it-works)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Datasets and Models](#datasets-and-models)
- [Tech Stack](#tech-stack)
- [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)

---

## How It Works

```mermaid
flowchart LR
    A[Camera image] --> B[Object detection<br/>CenterNet HG104]
    A --> C[Defect classifier<br/>InceptionV3]
    A --> D[Brand & volume classifier<br/>InceptionV3]
    B -- bounding box + type --> E[Feature vector]
    C -- intact / crushed --> E
    D -- brand --> E
    E --> F[Volume classifier<br/>Dense NN]
    F --> G[Deposit accepted + reward]
```

1. **Object detection** locates the item and labels it as `bottle`, `can`, `cup` or `nocup`.
2. **Defect classification** flags crushed or damaged items, whose bounding box no longer reflects their true size.
3. **Brand & volume classification** recognises the product from its packaging.
4. **Volume classification** combines the bounding-box geometry, object type, condition and brand into a tabular feature vector and predicts the container's volume class.

## Results

| Model | Architecture | Task | Test result |
|---|---|---|---|
| Object detection | CenterNet HourGlass104 512×512 | 4-class detection | Average Precision ≈ 0.76 |
| Defect classification | InceptionV3 (transfer learning) | Binary classification | Accuracy 0.95 · Macro F1 0.95 |
| Volume classification v1 | Dense NN | 5 classes, geometry features | Accuracy 0.83 · Macro F1 0.54 |
| **Volume classification v2** | Dense NN | 5 classes, geometry + brand | **Accuracy 0.99 · Macro F1 0.99** |

Adding the brand feature in v2 was the key improvement: v1 could not separate some volume classes from geometry alone and never predicted two of them, while v2 classifies all five correctly. Results come from small test sets (≈100 images) collected during the project, so they should be read as a proof of concept.

## Repository Structure

```
.
├── notebooks/
│   ├── 01_image_preprocessing.ipynb               # Cleaning, resizing, augmentation, background removal
│   ├── 02_object_detection_model.ipynb            # CenterNet detector (TF Object Detection API)
│   ├── 03_defective_classification_model.ipynb    # Intact vs. crushed classifier
│   ├── 04_volume_brand_classification_model.ipynb # Brand + volume image classifier
│   ├── 05_volume_dataset_generation.ipynb         # Builds the tabular dataset from models 02–04
│   ├── 06_volume_classification_model_v1.ipynb    # Volume classifier (geometry features)
│   └── 07_volume_classification_model_v2.ipynb    # Volume classifier (geometry + brand)
├── docs/
│   ├── project_presentation.pdf                   # Project and business presentation
│   └── flyer.pdf                                  # Awareness flyer
├── requirements.txt
└── README.md
```

The notebooks are numbered in pipeline order. Notebook 05 depends on the TFLite models produced by 02, 03 and 04, and notebooks 06–07 depend on the CSV files produced by 05.

## Getting Started

### Option 1: Google Colab (recommended for training)

Notebooks 02–05 were developed on **Google Colab** with a GPU runtime. Open a notebook in Colab, select *Runtime → Change runtime type → GPU*, and run the cells in order. These notebooks expect the datasets in your own Google Drive (see [Datasets and Models](#datasets-and-models)).

### Option 2: Local environment

```bash
git clone https://github.com/<your-username>/Reverse-Vending-Machine.git
cd Reverse-Vending-Machine
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Notebooks 01, 06 and 07 run comfortably on a CPU. Notebook 02 also requires the [TensorFlow Object Detection API](https://github.com/tensorflow/models/tree/master/research/object_detection); its installation steps are included in the notebook.

## Datasets and Models

Datasets and trained models are **not** stored in this repository because of their size. The notebooks download them from Google Drive (via `gdown`) or read them from a mounted Drive folder.

| Asset | Used in |
|---|---|
| `dataset_for_object_detection_model` (labelImg-annotated images) | 02 |
| `dataset_for_defective_non_defective_classification_model` | 03 |
| `dataset_for_volume_brand_classification` | 04 |
| `dataset_for_volume_classification_model` | 05 |
| `dataset_for_volume_classification_model_v1.csv` / `_v2.csv` | 06, 07 |

The images show common bottles and cans from the Tunisian market (e.g. Safia, Coca-Cola, Boga, Fourat).

## Tech Stack

- **Deep learning:** TensorFlow / Keras, TensorFlow Object Detection API, TensorFlow Lite
- **Computer vision:** OpenCV, Pillow, scikit-image, rembg
- **Data and ML:** NumPy, pandas, scikit-learn
- **Visualisation:** Matplotlib, seaborn
- **Annotation:** labelImg
- **Environment:** Google Colab, Jupyter

## Roadmap

- [ ] Finish data collection and retrain on the full dataset
- [ ] Benchmark other detection architectures (YOLO, SSD MobileNet) and classification backbones
- [ ] Add test metrics to the brand & volume classifier notebook
- [ ] Bundle the four TFLite models into a single inference script for the Raspberry Pi
- [ ] Build the user-facing interface and reward system

## Acknowledgements

- [TensorFlow 2 Detection Model Zoo](https://github.com/tensorflow/models/blob/master/research/object_detection/g3doc/tf2_detection_zoo.md) and [Keras Applications](https://keras.io/api/applications/) for pre-trained models
- Nicholas Renotte's [TensorFlow Object Detection course](https://www.youtube.com/watch?v=yqkISICHH-U) and [GenerateTFRecord](https://github.com/nicknochnack/GenerateTFRecord) script
- [labelImg](https://github.com/HumanSignal/labelImg) for image annotation
