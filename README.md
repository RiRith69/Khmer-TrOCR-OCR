# Khmer Handwritten Text Recognition

CADT Computer Vision Final Project · DSG1 Team 05

This project compares five models that turn an image of a single handwritten Khmer line into editable Unicode text. Khmer handwriting is challenging because consonants can stack and vowels can appear above, below, or on either side of a base character.

## Team and models

Each model links to its folder, where you can find the notebooks and README.

| Team member | Model |
| --- | --- |
| Chren Sophearith | [Khmer TrOCR](./Chren_Sophearith-Khmer-TrOCR-OCR/) |
| Touch Lyheng | [CRNN + CTC](./touchlyheng-Khmer_Handwritten_Text_Recognition-CRNN-CTC--main/) |
| Sren Seavchhy | [KhmerHW-CRNN](./KhmerHW-CRNN-main/) |
| Khorn Vannda | [PaddleOCR (PP-OCRv5 mobile)](./VANNDA_KHORN_Khmer_PaddleOCR_PPOCRv5/) |
| Vuthy Chanpiseth | [PARSeq-tiny](./Vuthy_Chanpiseth-khmer-handwriting-ocr-parseq-main/) |

## Dataset and evaluation

The Gold v1.0 dataset contains 2,017 handwritten lines from separate groups of writers across the training (1,606), validation (194), and test (217) sets. The team evaluated all five models on the same 217 test lines.

The [project paper](./DSG1_Team05_ComputerVision_Paper.pdf) compares character error rate (CER) and word error rate (WER). Lower scores indicate fewer errors. Khmer TrOCR achieved the lowest CER at **19.20%** using additional public training data. Among models trained on Gold alone, CRNN + CTC achieved the lowest CER at **21.70%**.

The paper reports results for PP-OCRv3. The PaddleOCR notebook in this repository uses PP-OCRv5 mobile.

## Project resources

- [Presentation slides](./DSG1_Team05_ComputerVision_Slide.pdf)
- [Recorded demo](./Demo/Recording%202026-12-21%20222332.mp4)
- [Models on Hugging Face](https://huggingface.co/Phearith/model/tree/main)
