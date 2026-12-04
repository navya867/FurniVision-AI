# Furniture Vision: YOLO26 Detection + Colour Attribute Extraction

A practical computer-vision project that detects furniture and home-decor objects in interior/product images, then estimates the dominant and secondary colours inside each detected bounding box.

**Core stack:** Ultralytics YOLO26, PyTorch, OpenCV, Python, Pandas and Streamlit.

## What it does

1. Detects 25 furniture/home-decor classes using a fine-tuned YOLO26 detector.
2. Crops each detected object using its bounding box.
3. Applies OpenCV K-means colour clustering to estimate the dominant and secondary colours.
4. Produces an annotated image plus CSV and JSON attribute reports.
5. Supports model training, validation, command-line inference and a small Streamlit demo.

> **Important scope:** The supplied Roboflow dataset labels object categories only. It does not contain interior-design-style, material, seating-capacity, leg-type, armrest or cushion labels. This repository therefore does not claim to predict those attributes. Colour is estimated algorithmically from detected image crops; it is not a separately trained colour classifier.

## Example output

For a detected sofa, an output record can look like:

```json
{
  "detection_id": 0,
  "object": "sofa",
  "detection_confidence": 0.91,
  "dominant_color": "gray",
  "secondary_color": "beige",
  "dominant_hex": "#858585",
  "secondary_hex": "#d1c0a0"
}
```

The values above are illustrative only. Actual outputs depend on the input image and trained weights.

## Dataset

The project is configured for the uploaded Roboflow Universe dataset:

- Project: [Furniture Detection – Roboflow Universe](https://universe.roboflow.com/work-qdj8q/furniture-dgrbn-zmzmb/dataset/1)
- Dataset format: YOLO object detection
- License stated in the supplied `data.yaml`: CC BY 4.0
- Supplied split: 1,341 training images and 355 validation images
- Supplied test split: not present in the uploaded ZIP
- Classes: 25
- The class distribution is imbalanced; for example, `wall-clock` has only three annotated instances across train and validation. Review per-class metrics and consider collecting more examples before drawing conclusions.

Class names:

`bed`, `candle`, `candlestick`, `carpet`, `chair`, `chandelier`, `comforter`, `console`, `cup`, `dining-table`, `floor-stand`, `flower`, `flower-pot-and-plant`, `lampshade`, `laundry-basket`, `pendant-lighting`, `pillow`, `plant`, `side-table`, `sofa`, `statue-and-antique`, `storage-box`, `vase`, `wall-clock`, `wall-lighting`.

### Dataset folder structure

Extract the Roboflow ZIP into `datasets/furniture/`:

```text
datasets/furniture/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
└── valid/
    ├── images/
    └── labels/
```

The scripts generate a corrected local Ultralytics YAML with absolute dataset root paths. This avoids the relative-path issue in the original exported `data.yaml`.

## Repository structure

```text
furniture-vision-yolo26/
├── app.py
├── configs/
│   └── classes.yaml
├── datasets/                  # add extracted dataset; not committed
├── scripts/
│   ├── train.py
│   ├── validate.py
│   └── predict.py
├── src/
│   └── furniture_vision/
│       ├── __init__.py
│       ├── color.py
│       ├── dataset.py
│       └── inference.py
├── .gitignore
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Setup

Python 3.10 or 3.11 is recommended.

```bash
git clone <your-github-repository-url>
cd furniture-vision-yolo26

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

For GPU training, install the PyTorch build compatible with your CUDA version using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Then install the remaining requirements.

Extract the dataset to `datasets/furniture/` or pass another dataset path to the scripts.

## Train YOLO26

Start with the nano model for a smaller dataset and faster experimentation:

```bash
python scripts/train.py --data datasets/furniture --model yolo26n.pt --epochs 100 --imgsz 640 --batch 16
```

For a larger GPU, try:

```bash
python scripts/train.py --data datasets/furniture --model yolo26s.pt --epochs 100 --imgsz 640 --batch 16
```

If GPU memory is limited, reduce `--batch` to `8` or `4`. For CPU training, pass `--device cpu` (training will be much slower).

Ultralytics downloads the pretrained YOLO26 weights the first time they are needed. Training outputs are written under `runs/furniture/yolo26n/`.

## Validate

```bash
python scripts/validate.py \
  --weights runs/furniture/yolo26n/weights/best.pt \
  --data datasets/furniture
```

Validation reports Precision, Recall, mAP50 and mAP50-95 and saves standard Ultralytics plots.

**Evaluation note:** The supplied ZIP has no test split. The validation split is used for model selection and the reported evaluation in this initial version. For a final unbiased estimate, create a separate held-out test split before reporting results.

## Predict + estimate colours

```bash
python scripts/predict.py \
  --weights runs/furniture/yolo26n/weights/best.pt \
  --source path/to/interior.jpg
```

Outputs are saved under `artifacts/predictions/`:

- `*_annotated.jpg` – bounding boxes labelled with object category and dominant colour
- `*_attributes.csv` – one row per detected object
- `*_attributes.json` – structured object and colour attributes

## Launch the demo

```bash
streamlit run app.py
```

Enter the trained `best.pt` path, upload an image, and inspect the annotated detections and downloadable attribute report.

## How colour estimation works

For every detected bounding box:

1. The image region is cropped.
2. A small edge margin is trimmed to reduce some background pixels.
3. The crop is resized for efficient processing.
4. OpenCV K-means clusters RGB pixels.
5. The two largest colour clusters are mapped to a basic named-colour palette.
6. The estimated names and representative HEX values are written to the output.

### Limitations

- Bounding boxes can contain background, so estimated colours may be inaccurate when the object occupies only part of the box.
- Lighting, shadows, reflections, image compression and patterned upholstery affect colour estimates.
- The palette is intentionally compact; similar colours can map to nearby names.
- This is image-crop colour analysis, not material recognition or semantic attribute classification.
- A future improvement is to train/use an instance-segmentation model so colour analysis uses object masks instead of rectangular crops.
- Interior style (e.g. modern, farmhouse, Scandinavian) needs a separate style-labelled dataset and a separate classifier. The current Roboflow labels do not provide those targets.

## Reproducibility and reporting

When publishing results, record:

- YOLO26 model size (`n`, `s`, `m`, `l`, `x`)
- Ultralytics and PyTorch versions
- image size, epochs, batch size and hardware
- validation Precision, Recall, mAP50 and mAP50-95
- examples where colour estimation succeeds and fails

Do not claim a model score until you have trained and evaluated the model on your own run.

## License and attribution

The Roboflow export's `data.yaml` identifies the dataset license as **CC BY 4.0** and provides the source URL above. Preserve attribution to the dataset creator and review the dataset page's terms before redistributing the dataset itself. This repository does not include the dataset files or trained weights.

Ultralytics is distributed under AGPL-3.0 (with separate enterprise licensing options). Review the [Ultralytics licensing page](https://www.ultralytics.com/license) before commercial use.

## Roadmap

- [ ] Add an independently held-out test split.
- [ ] Compare YOLO26n and YOLO26s.
- [ ] Add instance segmentation for more accurate colour extraction.
- [ ] Add a separate furniture-style classifier after obtaining style-labelled data.
- [ ] Add labelled material and sofa-component datasets for fabric/wood/metal, armrest and leg attributes.
