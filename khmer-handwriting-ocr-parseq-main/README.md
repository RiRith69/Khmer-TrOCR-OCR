# Khmer Handwritten Line OCR with PARSeq

Line-level Khmer handwritten text recognition for the CADT Computer Vision course project. Given an image of one handwritten text line, the model outputs its transcription.

This repository contains the **PARSeq** model of our group (other group members trained other models and compare against the same test set).

## Method in Short
- **Model:** [PARSeq](https://github.com/baudm/parseq) (Bautista & Atienza, ECCV 2022), cloned at runtime rather than vendored here.
- **Architecture:** Official PARSeq-tiny configuration (`embed_dim=192`, 12 encoder layers, 1 decoder layer, ~6.2M parameters).
- **Input:** RGB line image resized to height 48 px (aspect ratio preserved, at most 512 px wide, white padding on the right), normalized to `[-1, 1]`[cite: 5, 6].
- **Vocabulary:** Codepoint-level vocabulary built strictly from `train` labels (156 characters + 3 special tokens), NFC-normalized[cite: 5, 6].
- **Initialization:** Encoder initialized from official English PARSeq-tiny weights (positional embeddings resized from 8x16 to 12x64); decoder and embeddings/head trained from scratch[cite: 5, 6].
- **Training Data:** Class dataset, `train` split only (1,606 lines, 36 writers); no extra datasets or synthetic data[cite: 5, 6].
- **Augmentation (train only):** Small rotation, brightness/contrast/color jitter, Gaussian blur.
- **Optimization:** AdamW, one-cycle schedule, peak LR `2e-4`, weight decay `0.05`, batch size 16, mixed precision, up to 60 epochs; best checkpoint chosen by validation CER[cite: 5, 6].
- **Decoding:** Autoregressive greedy decoding with one refinement iteration.

## Results

**CER** (primary metric) is micro character error rate over Unicode code points after NFC normalization. **WER** uses space-separated tokens and is only approximate for Khmer.

| Run | Description | Val CER |
|---|---|---|
| EXP-02 | PARSeq trained from scratch, no augmentation | 0.924 |
| EXP-03 (final) | English-pretrained encoder + augmentation | 0.609 |
| EXP-04 | EXP-03 + stronger augmentation, dropout 0.2, stochastic depth (80 epochs; still improving when stopped) | 0.647 |

Test set (evaluated once with the final model, EXP-03; exact-match accuracy 1.4%, i.e., 3 of 217 lines):

| Split | CER | WER | Khmer CER | Latin CER | Mixed CER |
|---|---|---|---|---|---|
| Test (217 lines) | 0.635 | 1.060 | 0.637 (215 lines) | N/A (no Latin-only lines in test) | 0.486 (only 2 lines) |

Zero-shot baseline comparison on the same 217 test lines (same NFC normalization for prediction and label):

| Model | Test CER | Test WER | Khmer CER (215 lines) | Mixed CER (2 lines) | Exact Match |
|---|---|---|---|---|---|
| Empty prediction (trivial reference) | 1.000 | 1.000 | 1.000 | 1.000 | 0.0% |
| Netra-OCR, zero-shot (no training; built for printed Khmer) | **0.509** | 1.559 | 0.508 | 0.629 | 1.4% |
| PARSeq, English-pretrained encoder, fine-tuned on 1,606 lines (ours, EXP-03) | 0.635 | 1.060 | 0.637 | 0.486 | 1.4% |

- **Trained weights (Hugging Face):** [ChanpisethV/khmer-parseq-ocr](https://huggingface.co/ChanpisethV/khmer-parseq-ocr) (`best-epoch=54-val_cer=0.6094.ckpt`, 74.4 MB)[cite: 2, 5, 6]
- **Test predictions:** `predictions_test_final.csv` and `predictions_test_netra_zeroshot.csv`

## Repository Layout
```text
khmer_ocr_eda.ipynb                  # Dataset EDA and split/character checks
khmer_parseq_train_eval.ipynb        # Training + evaluation (Google Colab)
exp04_train.ipynb                    # EXP-04 training notebook
khmer_ocr_demo.ipynb                 # Upload a line image, see the recognised text
predictions_test_final.csv           # Model predictions on the test split
predictions_test_netra_zeroshot.csv  # Zero-shot Netra-OCR predictions on the test split
logs/                                # Training logs
requirements.txt                     # Python dependencies
README.md