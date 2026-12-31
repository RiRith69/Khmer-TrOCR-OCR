# Khmer Handwriting Recognition with PP-OCRv5

This CADT Computer Vision project fine-tunes PaddleOCR's **PP-OCRv5 mobile recognizer** to transcribe images of individual handwritten Khmer lines. Each input image should already contain a single line of text.

The [training and evaluation notebook](VANNDA_KHORN_Khmer_PaddleOCR_PPOCRv5.ipynb) runs in Google Colab. The Gold v1.0 dataset and trained checkpoints are separate from this folder.

## Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**, and select `VANNDA_KHORN_Khmer_PaddleOCR_PPOCRv5.ipynb`.
2. Under **Runtime → Change runtime type**, select a **T4 GPU**. Run Phase 0. On a fresh runtime, it installs `paddlepaddle-gpu==3.2.0`, clones PaddleOCR `v3.8.0`, and installs its requirements. Check that the output shows `CUDA build: True` and at least one GPU.
3. Run Phase 1 and mount Google Drive with the account that can access the course folder `Gold-Dataset-KHW`. Approve the additional sign-in prompt if the notebook needs to download the ZIP.
4. Run Phases 2–11 in order to check the dataset, prepare images, train the model, and compare predictions. Keep `RUN_FINAL_TEST = False` during development. Phase 12.1 can save a validation-only summary.

**Saved run status.** The notebook includes successful data and model checks, followed by a saved Phase 9 error, `ModuleNotFoundError: No module named 'paddle'`. It contains no final validation or test scores. If this error occurs, rerun Phase 0 in the active runtime and verify that it prints the Paddle version. If Colab requests a restart, restart the session and rerun the notebook from the top.

## Gold v1.0 dataset

Phase 1.2 looks for `khmer_hw_ocr_v1.0_gold.zip` or an extracted dataset in Google Drive before trying the shared course folder. If automatic access fails, add a shortcut to the ZIP in **My Drive** or place a copy in `My Drive/Khmer_Handwriting_Recognition/data/`. Then rerun Phase 1.2. For a custom location, set `SOURCE_OVERRIDE` to the mounted path of the ZIP or the directory containing all three splits.

| Split | Lines | Purpose |
| --- | ---: | --- |
| `train/` | 1,606 | Build the character dictionary and fine-tune the model |
| `val/` | 194 | Select the checkpoint and decoder |
| `test/` | 217 | Score the final selection once |

Each split contains a `metadata.csv` and the images referenced by `file_name`, relative to the split directory. The training and validation checks require `file_name`, `text`, `script`, `legibility`, `page_id`, and `writer_id`. The notebook verifies the split sizes and checks for overlapping writers and pages. It reads only `writer_id` and `page_id` from the test metadata until final evaluation.

## Training

The recognizer starts from Thai PP-OCRv5 mobile weights. It uses a PPLCNetV3 backbone, an SVTR neck, and a CTC output head. An auxiliary NRTR attention head contributes to the training loss.

Khmer marks can stack vertically, so several Unicode code points may occupy a narrow part of an image. The notebook resizes each line to 48 pixels high and stretches it horizontally by a factor of three to give CTC more positions for those characters. It pads shorter lines on the right and fits longer lines into 1,600 pixels. The model produces 200 CTC steps per line.

| Setting | Value |
| --- | --- |
| Epochs / batch size | 30 / 8 |
| Learning rate | 0.0003 with 2 warm-up epochs |
| Random seed | 42 |
| Label normalization | Unicode NFC, preserving spaces, case, and punctuation |
| Vocabulary | 155 training code points plus space and the CTC blank, giving 157 classes |
| Training augmentation | Noise, jitter, blur, and color changes. TIA warping, cropping, and inversion are disabled. |

## Evaluation

During training, PaddleOCR saves `best_accuracy` using the validation `norm_edit_dis` score. Phase 10 compares that checkpoint and `latest` using both greedy decoding and CTC prefix beam search with beam width 10. The lowest validation character error rate wins. Ties favor greedy decoding, then `best_accuracy`.

- **Character error rate (CER)** counts character edits across all lines divided by the total number of reference Unicode code points, including spaces.
- **Word error rate (WER)** uses the same calculation on whitespace-separated tokens. This measures errors between space-delimited segments, which can contain multiple Khmer words.
- **Exact-line accuracy** is the fraction of predictions that match the full reference after NFC normalization.

Once the selection is final, set `RUN_FINAL_TEST = True` in Phase 12 and run that cell once. Rerun Phase 12.1 to include the test scores in `paper_numbers.json`. Later executions of Phase 12 reuse the saved `final_test_record.json` for that run.

## Saved files and resuming training

The notebook stores persistent files under `My Drive/Khmer_Handwriting_Recognition/`. The default `RUN_NAME` is `paddleocr_ppocrv5_mobile_stretch3_notia`.

| Directory | Contents |
| --- | --- |
| `pretrained/` | Downloaded Thai recognition weights |
| `checkpoints/<RUN_NAME>/` | Training configuration, `run_fingerprint.json`, `train.log`, and the `latest` and `best_accuracy` checkpoints |
| `outputs/<RUN_NAME>/` | Dataset summaries, `khmer_dict.txt`, training curves, `validation_comparison.csv`, predictions, error reports, and `paper_numbers.json` |

After a disconnect, rerun the notebook from the top with the same Drive account and settings. This rebuilds temporary files in Colab. Phase 9 reads `latest.states` to resume from the last saved epoch or skip completed training. If Phase 6 reports a settings mismatch, restore the original settings or choose a new `RUN_NAME` in Phase 1.2 for a separate experiment.
