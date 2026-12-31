"""Package Lyheng's recorded Gold v1.0 result without retraining or rerunning inference."""
import argparse
import csv
import hashlib
import io
import json
import math
import shutil
import tempfile
import unicodedata
import zipfile
from pathlib import Path

import torch

# The hash covers only the sorted filenames, with a newline between names.
# It catches missing, extra or substituted IDs without distributing the test labels.
TEST_ID_DIGEST = "0a76166b33a2a39cb8ef8b3e3979568823d507e8a1293a8629c8ec4401466e19"
DECODER = "CTC prefix beam (10)"
RUN = "2 · Enhanced"
CHECKPOINT = "selected_crnn_ctc.pt"
CSV_NAME = "test_predictions.csv"
PROJECT = "Khmer_Handwriting_Recognition"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def nfc(s):
    return unicodedata.normalize("NFC", s)


def distance(a, b):
    """Levenshtein distance for Unicode code points or whitespace tokens."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j]+1, current[-1]+1, previous[j-1]+(x != y)))
        previous = current
    return previous[-1]


def read_results(path):
    # csv.DictReader keeps "NA", leading zeros, punctuation and empty predictions.
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        require(all(headers.count(k) == 1 for k in ("file_name", "prediction", "reference")),
                "Choose the original detailed test_predictions.csv from outputs/crnn_ctc_augmented.")
        rows = list(reader)
    require(len(rows) == 217, f"Expected 217 test lines, found {len(rows)}.")
    names = []
    pairs = []
    totals = dict(char_errors=0, reference_chars=0, word_errors=0, reference_words=0)
    for i, row in enumerate(rows, 1):
        require(None not in row and all(row[k] is not None for k in ("file_name", "reference", "prediction")),
                f"Malformed CSV row {i}. Use the original saved file.")
        filename = row["file_name"]
        ref, pred = nfc(row["reference"]), nfc(row["prediction"])
        require(filename.strip() and ref.strip(), f"Missing ID or reference at row {i}.")
        names.append(filename)
        # Only these two fields can leave this function as per-line data.
        pairs.append((filename, pred))
        totals["char_errors"] += distance(ref, pred)
        totals["reference_chars"] += len(ref)
        totals["word_errors"] += distance(ref.split(), pred.split())
        totals["reference_words"] += len(ref.split())
    require(len(set(names)) == 217, "Duplicate test filenames.")
    found = hashlib.sha256("\n".join(sorted(names)).encode("utf-8")).hexdigest()
    require(found == TEST_ID_DIGEST, "The filename list does not match the official Gold v1.0 test split.")
    return pairs, totals


def check_run(bundle, record, totals):
    """Check the chosen model against the original project-wide test record."""
    require(record.get("split") == "test" and record.get("run_name") == "crnn_ctc_augmented",
            "This is not the recorded official test on the augmented run.")
    for obj in (record, bundle):
        require((obj.get("training_run"), obj.get("epoch"), obj.get("decoder")) == (RUN, 47, DECODER),
                "Expected enhanced augmentation, epoch 47, prefix beam width 10.")
    require(bundle.get("beam_width") == 10, "Incorrect beam width.")
    expected = record.get("checkpoint_sha256", "")
    require(len(expected) == 64 and expected == bundle.get("source_sha256"),
            "The model and official record point to different training checkpoints.")
    require(len(bundle.get("vocab", [])) == 156 and
            tuple(bundle["model"]["classifier.1.weight"].shape) == (157, 384),
            "Unexpected character set or classifier size.")
    val = bundle["selected_validation"]
    require(val["lines"] == 194 and val["char_errors"] == 1152 and
            f'{val["cer"]:.3%}' == '18.023%', "Different validation result.")
    metrics = record["metrics"]
    require(metrics["lines"] == 217 and metrics["normalization"] == "NFC" and
            metrics["word_rule"] == "whitespace", "Check the recorded scoring rules.")
    require(all(metrics[k] == v for k, v in totals.items()),
            "Saved predictions and official edit totals disagree. Restore the matching files.")
    cer = totals["char_errors"] / totals["reference_chars"]
    wer = totals["word_errors"] / totals["reference_words"]
    require(math.isclose(cer, metrics["cer"]) and math.isclose(wer, metrics["wer"]) and
            (f"{cer:.3%}", f"{wer:.3%}") == ("21.702%", "85.742%"),
            "The saved scores do not match the reported test run.")
    return cer, wer


def export_csv(pairs):
    buf = io.StringIO(newline="")
    out = csv.writer(buf, lineterminator="\r\n")
    out.writerow(["line_id", "predicted_text"])
    out.writerows(pairs)
    data = buf.getvalue().encode("utf-8-sig")
    # Reopen the saved text to verify commas, Khmer marks and quotes round-trip.
    decoded = list(csv.reader(io.StringIO(data.decode("utf-8-sig"), newline="")))
    require(decoded[0] == ["line_id", "predicted_text"] and
            decoded[1:] == [list(pair) for pair in pairs], "CSV verification failed.")
    return data


def package(project):
    """Keep originals untouched. Each successful run creates a separate folder."""
    project = Path(project)
    model_file = project / "checkpoints/crnn_ctc_augmented" / CHECKPOINT
    detail_file = project / "outputs/crnn_ctc_augmented" / CSV_NAME
    marker = project / "outputs/final_test_record.json"
    missing = [str(p) for p in (model_file, detail_file, marker) if not p.is_file()]
    if missing:
        raise FileNotFoundError("Check your Google account and project folder. Restore these original files:\n"
                                + "\n".join(missing))
    record = json.loads(marker.read_text(encoding="utf-8-sig"))
    pairs, totals = read_results(detail_file)
    bundle = torch.load(model_file, map_location="cpu", weights_only=True)
    cer, wer = check_run(bundle, record, totals)
    csv_data = export_csv(pairs)
    # Create the hand-in outside the training and output folders.
    output = Path(tempfile.mkdtemp(prefix="CRNN_Submission_", dir=project))
    weights = output / CHECKPOINT
    shutil.copyfile(model_file, weights)
    require(digest(weights) == digest(model_file), "Checkpoint copy did not match.")
    (output / CSV_NAME).write_bytes(csv_data)
    packed = output / "CRNN_Weights_and_Predictions.zip"
    with zipfile.ZipFile(packed, "w", compression=zipfile.ZIP_STORED) as z:
        z.write(weights, CHECKPOINT)
        z.write(output / CSV_NAME, CSV_NAME)
    with zipfile.ZipFile(packed) as z:
        require(z.testzip() is None and z.namelist() == [CHECKPOINT, CSV_NAME] and
                z.read(CSV_NAME) == csv_data, "ZIP verification failed.")
    print(f"Verified {len(pairs)} Gold test IDs. CER {cer:.3%}, WER {wer:.3%}.")
    print("Submission folder:", output)
    print("CSV columns: line_id, predicted_text")
    print("Empty predictions preserved:", sum(pred == "" for _, pred in pairs))
    print("Weights SHA-256:", digest(weights))
    return packed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Folder containing checkpoints/ and outputs/")
    print(package(parser.parse_args().project))
