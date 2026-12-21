# Khmer TrOCR OCR

This project fine-tunes a Khmer TrOCR model for handwritten Khmer text recognition and evaluates its predictions against the ground-truth text.

The notebooks used in this project are:
- `Chren_Sophearith-EDA.ipynb` — explores the extracted dataset, displays sample images and labels, and checks Khmer Unicode text.
- `Chren_Sophearith-Khmer-TrOCR-OCR.ipynb` — loads the pretrained model, fine-tunes it, saves the best checkpoint, and evaluates OCR predictions.

## 1. Model

- **Base model:** [`lkhapple/Khmer-TrOCR-OCR`](https://huggingface.co/lkhapple/Khmer-TrOCR-OCR)
- **Architecture:** `VisionEncoderDecoderModel` with a TrOCR processor.
- **Task:** image-to-text recognition for Khmer text.
- **Training environment:** Google Colab. The notebook checks CUDA availability and was run with a Tesla T4 GPU.

The image processor converts each input image into pixel values. The Khmer tokenizer converts the target transcription into token IDs. The model learns to generate the transcription from the image.

## 2. Dataset structure

The training notebook expects the dataset ZIP to contain the following directories:

```text
dataset/
├── train/
│   ├── metadata.csv
│   └── image files...
├── val/                 # or validation/
│   ├── metadata.csv
│   └── image files...
└── test/
    ├── metadata.csv
    └── image files...
```

Each `metadata.csv` must contain these columns:

| Column | Description |
|---|---|
| `file_name` | Image filename, relative to its split directory |
| `text` | Ground-truth Khmer transcription |

The notebook's recorded run loaded **5,807 training samples** and **194 validation samples**. The held-out test split used for evaluation contained **217 samples** in the recorded evaluation run. These counts may differ if the dataset is changed.

## 3. Environment and setup

Run the notebooks in Google Colab.

1. Upload the dataset ZIP to Google Drive.
2. Open `Chren_Sophearith-EDA.ipynb` and `Chren_Sophearith-Khmer-TrOCR-OCR.ipynb` in Colab.
3. Select **Runtime → Change runtime type → T4 GPU** (or another available GPU).
4. Run the notebook cells in order.

The training notebook installs the required packages:

```bash
pip install torch torchvision transformers datasets evaluate jiwer accelerate pandas pillow
```

It also mounts Google Drive, extracts the ZIP to `/content/dataset`, and uses the local Colab storage for faster image loading and checkpoint writing.

### Update the dataset and output paths

In the training notebook, update `ZIP_PATH` to the location of your dataset ZIP in Google Drive. Update `DRIVE_SAVE_DIR` if you want the trained model saved to a different Drive folder.

The notebook detects whether the extracted ZIP contains `train/` directly or has one enclosing folder. It then looks for `train/`, `val/` (or `validation/`), and `test/`.

## 4. Dataset preparation

The training notebook performs the following preparation:

1. Reads each split's `metadata.csv` using UTF-8 encoding.
2. Removes rows where `file_name` or `text` is missing.
3. Opens each image and converts it to RGB.
4. Normalizes Khmer text with Unicode NFC normalization and whitespace cleanup. The later 40-epoch training cell also removes zero-width spaces (`\u200b`).
5. Applies light augmentation to training images only:
   - brightness and contrast jitter;
   - small rotation, translation, and scale changes.
6. Converts images to processor pixel values and text to tokenizer IDs.
7. Replaces padding token IDs in the labels with `-100`, so padding is ignored by the training loss.

The validation and test images are not augmented.

## 5. Train the model

The notebook contains earlier 20-epoch experiments and a later **40-epoch training configuration**. To reproduce the final configuration in the notebook, run the 40-epoch section (the section headed `40 Epoch`) after the setup and dataset preparation. Avoid running an earlier training section immediately before it unless you intentionally want to run that experiment too.

The 40-epoch configuration is:

| Setting | Value |
|---|---:|
| Pretrained model | `lkhapple/Khmer-TrOCR-OCR` |
| Maximum target length | 96 tokens |
| Per-device training batch size | 4 |
| Gradient accumulation steps | 4 |
| Effective batch size | 16 |
| Learning rate | `1.5e-5` |
| Maximum epochs | 40 |
| Learning-rate scheduler | Cosine |
| Warmup | 8% of total training steps |
| Weight decay | 0.01 |
| Label smoothing | 0.1 |
| Mixed precision | FP16 when CUDA is available |
| Evaluation frequency | Every epoch |
| Early stopping patience | 6 evaluations |
| Best-checkpoint metric | CER (lower is better) |

Training uses Hugging Face `Seq2SeqTrainer`. At each epoch, it evaluates on the validation split and saves a checkpoint. `load_best_model_at_end=True` and `metric_for_best_model="cer"` select the checkpoint with the lowest validation CER. Early stopping can stop training before all 40 epochs if validation CER stops improving.

The training section checks for an existing checkpoint in `CHECKPOINT_DIR` and resumes from it when found. The notebook saves the selected model and processor to `DRIVE_SAVE_DIR` in Google Drive. In the provided notebook, the paths are:

```python
CHECKPOINT_DIR = "/content/drive/MyDrive/Year 4 course/Computer Vision/khmer_trocr_40ep_checkpoints"
DRIVE_SAVE_DIR = "/content/drive/MyDrive/Year 4 course/Computer Vision/best_model_40ep"
```

Change these paths to match your own Google Drive folders.

## 6. Evaluate the trained model

Use the held-out **test** split for final evaluation. Do not use test results to select training checkpoints; checkpoint selection is based on validation CER.

The notebook's evaluation workflow loads the saved model and processor, generates text for batches of test images, normalizes predictions and references, and calculates:

- **CER (Character Error Rate):** edit distance at the character level divided by the number of reference characters. Lower is better.
- **WER (Word Error Rate):** edit distance at the word level divided by the number of reference words. Lower is better.
- **Exact line match:** percentage of samples for which the predicted transcription exactly matches the normalized ground-truth transcription. Higher is better.

### Evaluation code

After training, run an evaluation cell based on the evaluation section in the notebook. Set `MODEL_DIR` to the folder where the 40-epoch model was saved. The following is a standalone test-split evaluation example using the same model, processor, normalization, generation approach, and metrics:

```python
import os
import unicodedata
import pandas as pd
import torch
import evaluate
from PIL import Image
from tqdm.auto import tqdm
from transformers import VisionEncoderDecoderModel, TrOCRProcessor

MODEL_DIR = "/content/drive/MyDrive/Year 4 course/Computer Vision/best_model_40ep"
TEST_DIR = "/content/dataset/test"
TEST_CSV = os.path.join(TEST_DIR, "metadata.csv")

device = "cuda" if torch.cuda.is_available() else "cpu"

processor = TrOCRProcessor.from_pretrained(MODEL_DIR)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_DIR).to(device)
model.eval()

cer_metric = evaluate.load("cer")
wer_metric = evaluate.load("wer")

def normalize_khmer(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text).replace("\u200b", "")
    return " ".join(text.split()).strip()

df = (
    pd.read_csv(TEST_CSV, encoding="utf-8-sig")
    .dropna(subset=["file_name", "text"])
    .reset_index(drop=True)
)

predictions = []
references = [normalize_khmer(text) for text in df["text"]]

batch_size = 16
for start in tqdm(range(0, len(df), batch_size), desc="Evaluating test split"):
    filenames = df["file_name"].iloc[start:start + batch_size]
    images = [
        Image.open(os.path.join(TEST_DIR, str(filename))).convert("RGB")
        for filename in filenames
    ]

    pixel_values = processor(images, return_tensors="pt").pixel_values.to(device)

    with torch.no_grad():
        generated_ids = model.generate(
            pixel_values,
            max_length=96,
            num_beams=4,
            early_stopping=True,
        )

    decoded = processor.batch_decode(generated_ids, skip_special_tokens=True)
    predictions.extend(normalize_khmer(text) for text in decoded)

valid_pairs = [
    (prediction, reference)
    for prediction, reference in zip(predictions, references)
    if reference
]

preds_clean = [pair[0] for pair in valid_pairs]
refs_clean = [pair[1] for pair in valid_pairs]

cer = cer_metric.compute(
    predictions=preds_clean,
    references=refs_clean,
) * 100

wer = wer_metric.compute(
    predictions=preds_clean,
    references=refs_clean,
) * 100

exact_matches = sum(
    prediction == reference
    for prediction, reference in valid_pairs
)
exact_match = exact_matches / len(valid_pairs) * 100

print(f"Test samples evaluated: {len(valid_pairs)}")
print(f"Test CER: {cer:.2f}%")
print(f"Test WER: {wer:.2f}%")
print(f"Exact line match: {exact_match:.2f}% ({exact_matches}/{len(valid_pairs)})")
```

To inspect individual results, compare each predicted transcription with its ground-truth text. Reviewing both correct and incorrect examples helps identify common recognition errors.

## 7. Results recorded in the notebook

The notebook contains more than one training/evaluation experiment. The following results are from the recorded evaluation cell that loaded the saved 20-epoch model; they are **not presented as results for the later 40-epoch run**.

| Split | Samples | CER (lower is better) | WER (lower is better) | Exact line match |
|---|---:|---:|---:|---:|
| Validation | 194 | 17.32% | 70.44% | 15.98% |
| Test | 217 | 19.20% | 80.35% | 12.44% |

The notebook also contains an earlier test evaluation reporting CER of 21.49% and WER of 82.85%. These figures belong to a different run/evaluation cell. Re-run evaluation on the model checkpoint you intend to report, and record that checkpoint path alongside its metrics.

## 8. Output files

The training process saves the model weights, model configuration, generation configuration, and processor/tokenizer files in the selected `DRIVE_SAVE_DIR`. Keep the complete saved directory together; the evaluation code loads both the model and processor from that directory.

The evaluation notebook code can also export per-image predictions, ground-truth text, and sample CER to a CSV file for error inspection.

## 9. Notes

- Use the validation split during training and the test split for final reporting.
- Keep the dataset split and metadata files consistent between training and evaluation.
- If CUDA is unavailable, training may run on CPU and will be substantially slower.
- If you change the dataset, model, or training hyperparameters, run evaluation again rather than reusing the results listed above.
