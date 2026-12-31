# Khmer handwriting recognition with CRNN + CTC

Touch Lyheng, CADT Computer Vision project

This recognizer turns a cropped image of one handwritten line into Unicode text. I trained the same CRNN twice with different image augmentation. The best setting on validation was **enhanced augmentation at epoch 47 with CTC prefix beam search of width 10**.

On 217 official test lines it reached **21.702% character error rate (CER)** and **85.742% word error rate (WER)**. Lower is better. The class dataset and saved predictions stay private. The instructor receives the weights and predictions separately.

## Choose a starting point

| Goal | File |
| --- | --- |
| Package the original completed run from Drive | [03_Export_Submission.ipynb](notebooks/03_Export_Submission.ipynb) |
| Read a new line or evaluate the selected weights on validation | [evaluate.py](evaluate.py) |
| Reproduce the light training run | [01_Light.ipynb](notebooks/01_Light.ipynb) |
| Reproduce enhanced training and compare both runs | [02_Enhanced.ipynb](notebooks/02_Enhanced.ipynb) |
| Review the recorded scores | [Validation](results/validation.csv) and [official test](results/test_summary.csv) |

## 1. Prepare the course data

Use an authorized copy of Khmer Handwritten Line OCR v1.0 Gold. Keep the instructor's split of 1,606 training, 194 validation and 217 test lines. Each split has a metadata file and the PNG files named in it. The metadata fields are `file_name`, `text`, `script`, `legibility`, `page_id` and `writer_id`.

1. In My Drive, put `khmer_hw_ocr_v1.0_gold.zip` or its shortcut in `Khmer_Handwriting_Recognition/data/`. A shortcut to the course folder named `Gold-Dataset-KHW` inside `data/` also works.
2. In [Google Colab](https://colab.research.google.com/), upload the notebook you need. Use a GPU for training. Both original runs used a Tesla T4.
3. Approve Drive access for your course account. If automatic detection fails, set `SOURCE_OVERRIDE` in Phase 1.2 to the complete ZIP path or the folder containing `train/`, `val/` and `test/`. The first training run needs internet access to fetch the ImageNet initialization.

For an independent reproduction, use a fresh Drive project or a separate account so that your new outputs stay separate from the recorded run. In both training notebooks use the same `PROJECT_DIR`. Retain the old project if you already have a final score.

## 2. Train the two experiments

1. Run **01_Light** from top to bottom. Phase 2 checks split sizes. Phase 9 trains and saves checkpoints. Phase 10 scores validation only. Keep `checkpoints/crnn_ctc_single/best.pt`.
2. Run **02_Enhanced** from top to bottom on the same data. It starts a separate training run with the same initialization strategy. The first checkpoint is used for comparison only. Leave `RUN_FINAL_TEST = False`.
3. After a disconnect, run the corresponding notebook again. Each run resumes from its own `latest.pt`. The best checkpoint is the epoch with the lowest greedy validation CER.
4. In Phase 10.3 of **02_Enhanced**, check all four validation results. Phase 12.1 saves the winner to `checkpoints/crnn_ctc_augmented/selected_crnn_ctc.pt`. It includes weights, vocabulary, configuration, validation score and the chosen decoder. A new run can produce slightly different scores.

### Model and training settings

The input is a grayscale line, 64 pixels high. We preserve the aspect ratio, adjust contrast and pad the width to a multiple of four. We build the vocabulary from NFC-normalized training text only.

The CNN uses ImageNet-initialized ResNet-18 through layer 3 with a horizontal stride of four. A projection reduces 1,024 features to 256. Two bidirectional LSTM layers use 192 hidden units per direction. The classifier produces 157 scores per time step for 156 code points and one CTC blank. CTC learns from whole-line transcriptions.

| Setting | Both experiments |
| --- | --- |
| Training | Up to 50 epochs, batch size 8, seed 42 |
| AdamW | CNN learning rate 0.0001, other layers 0.001, weight decay 0.0001 |
| Dropout | 0.10 after projection, 0.20 between LSTM layers |
| Gradient clipping | Maximum norm 5 |
| Learning rate | ReduceLROnPlateau on validation CER, factor 0.5, patience 4 |
| Early stopping | After at least 15 epochs, patience 12 |

Light augmentation varies brightness, contrast and slant. Enhanced augmentation also varies width, adds small rotations and sometimes adds noise. It leaves 15% of the lines unchanged on average. Only training images receive random transformations.

## 3. Evaluate the selected model without retraining

Download the selected checkpoint from the course submission. Place it under `weights/` locally. Extract the Gold archive to `data/khmer_hw_ocr_v1.0_gold/`. The directory supplied to `--dataset` must contain `val/metadata.csv`.

With Python 3.10 or later, run the following from the repository root in a fresh environment. Use matching PyTorch and torchvision builds. Colab already provides the training dependencies.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python evaluate.py --weights weights/selected_crnn_ctc.pt --dataset data/khmer_hw_ocr_v1.0_gold
```

This reads only validation images and uses the decoder stored in the checkpoint. For a single cropped image, replace the last argument with your own image path.

```bash
python evaluate.py --weights weights/selected_crnn_ctc.pt --image my_line.png
```

Normalize both reference and prediction to NFC. CER is the sum of character edits divided by the total number of reference code points. WER uses the same formula on whitespace-separated tokens. Spaces count in CER. Each edit is an insertion, deletion or substitution. Both metrics use totals over the full split.

### Recorded validation results

| Augmentation | Best epoch | Decoder | CER | WER |
| --- | ---: | --- | ---: | ---: |
| Light | 44 | Greedy | 21.730% | 85.714% |
| Light | 44 | Beam (10) | 21.715% | 85.714% |
| Enhanced | 47 | Greedy | 18.273% | 77.183% |
| **Enhanced** | **47** | **Beam (10)** | **18.023%** | **76.984%** |

Each run completed 50 epochs. The two decoders read the same scores from each run. With beam search, enhanced augmentation reduced validation CER by 3.692 percentage points and reduced edits from 1,388 to 1,152. Beam search improved on greedy decoding by 0.250 percentage points within the enhanced run.

## 4. Keep the official test separate

The original run already has a final test result. Leave the test switch off. The project record lives at `outputs/final_test_record.json`. Do not remove it to repeat comparisons.

For an authorized evaluation on a previously unused split, first finish selection on validation. In **02_Enhanced**, Phase 12.2, set `RUN_FINAL_TEST = True` for the final cell once, then switch it back to `False`. Leave `HELD_OUT_DIR = None` unless the instructor supplies a separate labeled line set. Use the same weights and decoder for that set. The scores here cover the 217-line test only.

| Script | Test lines | CER |
| --- | ---: | ---: |
| Khmer | 215 | 21.760% |
| Latin | 0 | N/A |
| Mixed | 2 | 15.714% |

Two mixed lines are insufficient to estimate performance on mixed writing. The model missed 53 spaces and inserted 26. Splitting on whitespace means one spacing error can affect several tokens.

## 5. Export the completed course submission

Open **03_Export_Submission** in Colab with the original Drive account. Run all cells on CPU. This standalone notebook checks the original enhanced run against the recorded scores. It needs the following existing files under `My Drive/Khmer_Handwriting_Recognition/`.

- `checkpoints/crnn_ctc_augmented/selected_crnn_ctc.pt`
- `outputs/crnn_ctc_augmented/test_predictions.csv`
- `outputs/final_test_record.json`

It checks the 217 filenames, the selected checkpoint metadata, and saved edit totals. It writes a new `CRNN_Submission_...` folder and downloads a ZIP containing the model and the submission CSV. The CSV has exactly two columns, `line_id` and `predicted_text`. Each ID is the complete PNG filename, including its extension. The export preserves the recorded line order, spacing and empty predictions. The original detailed CSV includes reference labels and stays private.

For the same export from a local copy of the original project, run the following command.

```bash
python export_submission.py /path/to/Khmer_Handwriting_Recognition
```

The exporter is specific to the original recorded run. For a new research run, report its own results separately. The repository excludes the dataset, detailed predictions and model binaries. Submit weights and predictions through the course's approved channel.
