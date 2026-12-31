"""Validation and single-line inference with the exported CRNN and its saved CTC decoder."""
import argparse
import csv
import heapq
import json
import math
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torchvision.models import resnet18, ResNet18_Weights

IMAGE_HEIGHT, WIDTH_STRIDE = 64, 4
BLANK_ID, BEAM_WIDTH = 0, 10
HIDDEN_SIZE, DROPOUT = 192, 0.20
GREEDY, BEAM = "Greedy", "CTC prefix beam (10)"

def normalize_text(text):
    # Preserve spaces, case, punctuation and Khmer marks.
    return unicodedata.normalize("NFC", text)

def resized_width(width, height):
    return max(WIDTH_STRIDE, round(width * IMAGE_HEIGHT / height))

def preprocess_image(image):
    image = ImageOps.exif_transpose(image).convert("L")
    w = resized_width(*image.size)
    image = image.resize((w, IMAGE_HEIGHT), Image.Resampling.BILINEAR)
    image = ImageOps.autocontrast(image, cutoff=0.4)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    extra = (-image.width) % WIDTH_STRIDE
    pixels = np.pad(pixels, ((0, 0), (0, extra)), constant_values=1.0)
    return torch.from_numpy(pixels).unsqueeze(0)   # [1, 64, width]

class KhmerCRNN(nn.Module):
    def __init__(self, num_classes, hidden_size=HIDDEN_SIZE, dropout=DROPOUT, pretrained=False):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        base = resnet18(weights=weights)
        # Only reduce the height in these two stages. Horizontal stride stays at 4.
        for block in (base.layer2[0], base.layer3[0]):
            block.conv1.stride = (2, 1)
            block.downsample[0].stride = (2, 1)
        self.cnn = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool,
                                 base.layer1, base.layer2, base.layer3)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.project = nn.Sequential(
            nn.Linear(256 * (IMAGE_HEIGHT // 16), 256),
            nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.10)
        )
        self.rnn = nn.LSTM(256, hidden_size, num_layers=2, dropout=dropout,
                           bidirectional=True, batch_first=True)
        self.classifier = nn.Sequential(nn.LayerNorm(2 * hidden_size),
                                        nn.Linear(2 * hidden_size, num_classes))
        # Start with a moderate blank probability for positions between characters.
        with torch.no_grad():
            self.classifier[-1].bias[BLANK_ID] = math.log(num_classes - 1)

    def forward(self, images, lengths):
        rgb = (images - self.mean) / self.std
        features = self.cnn(rgb)                # [B, 256, 4, T]
        sequence = features.permute(0, 3, 1, 2).flatten(2)
        sequence = self.project(sequence)
        packed = pack_padded_sequence(sequence, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        packed, _ = self.rnn(packed)
        output, _ = pad_packed_sequence(packed, batch_first=True)
        logits = self.classifier(output)
        return logits.float().log_softmax(-1).transpose(0, 1).contiguous()

def greedy_decode(log_probs, input_lengths, characters):
    best = log_probs.detach().argmax(dim=-1).transpose(0, 1).cpu().tolist()
    output = []
    for path, length in zip(best, input_lengths.tolist()):
        previous = None
        tokens = []
        for token in path[:length]:
            if token != BLANK_ID and token != previous:
                tokens.append(characters[token - 1])
            previous = token
        output.append("".join(tokens))
    return output

def edit_distance(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for i, ref in enumerate(reference, 1):
        current = [i]
        for j, pred in enumerate(prediction, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ref != pred)))
        previous = current
    return previous[-1]

WER_RULE = "whitespace"

def word_tokens(nfc_text):
    return nfc_text.split()

def compute_metrics(references, predictions):
    refs = [normalize_text(t) for t in references]
    preds = [normalize_text(t) for t in predictions]
    if not refs or len(refs) != len(preds):
        raise ValueError("Provide one prediction for each reference line.")
    n_chars = sum(map(len, refs))
    n_words = sum(len(word_tokens(r)) for r in refs)
    if n_chars == 0 or n_words == 0:
        raise ValueError("The split needs reference characters and word tokens for CER and WER.")
    char_errors = sum(edit_distance(r, p) for r, p in zip(refs, preds))
    word_errors = sum(edit_distance(word_tokens(r), word_tokens(p)) for r, p in zip(refs, preds))
    return {
        "cer": char_errors / n_chars, "wer": word_errors / n_words,
        "line_accuracy": sum(r == p for r, p in zip(refs, preds)) / len(refs),
        "lines": len(refs), "char_errors": char_errors, "reference_chars": n_chars,
        "word_errors": word_errors, "reference_words": n_words,
        "normalization": "NFC", "word_rule": WER_RULE,
    }

def prefix_beam(probabilities, characters, width=10):
    # Key = partial text. Values = mass ending in blank and mass ending in a character.
    beam = {"": (1.0, 0.0)}
    for probs in probabilities:
        next_beam = {}
        for text, (p_blank, p_text) in beam.items():
            total = p_blank + p_text
            same = next_beam.setdefault(text, [0.0, 0.0])
            same[0] += total * probs[0]
            last = text[-1:]
            for token, prob in zip(characters, probs[1:]):
                if token == last:
                    same[1] += p_text * prob
                    extension = p_blank * prob
                else:
                    extension = total * prob
                if extension:
                    next_beam.setdefault(text + token, [0.0, 0.0])[1] += extension
        top = heapq.nlargest(width, next_beam.items(), key=lambda item: sum(item[1]))
        # A common scale prevents numeric underflow on long lines.
        scale = sum(a+b for _, (a,b) in top)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid network probabilities. Check the model and images.")
        beam = {text: (a/scale, b/scale) for text, (a,b) in top}
    return max(beam, key=lambda text: sum(beam[text]))

def beam_decode(log_probs, lengths, characters):
    probs = log_probs.detach().cpu().double().exp().transpose(0, 1)
    return [prefix_beam(seq[:n].tolist(), characters, BEAM_WIDTH)
            for seq, n in zip(probs, lengths.tolist())]


def load_model(path, device):
    """Read an inference bundle without downloading ImageNet or retraining."""
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    config = bundle["config"]
    if (config["image_height"], config["width_stride"]) != (IMAGE_HEIGHT, WIDTH_STRIDE):
        raise ValueError("This checkpoint uses a different image size or stride.")
    vocab = bundle["vocab"]
    net = KhmerCRNN(len(vocab)+1, config["hidden_size"], config["dropout"])
    net.load_state_dict(bundle["model"], strict=True)
    decoder = bundle.get("decoder")
    if decoder not in (GREEDY, BEAM) or (decoder == BEAM and bundle.get("beam_width") != BEAM_WIDTH):
        raise ValueError("Use selected_crnn_ctc.pt with its saved decoder, not best.pt or latest.pt.")
    return net.to(device).eval(), vocab, (beam_decode if decoder == BEAM else greedy_decode), config


@torch.inference_mode()
def read_lines(paths, net, vocab, decoder, device):
    """Match the training notebook's white right padding and per-line valid lengths."""
    images = []
    for path in paths:
        with Image.open(path) as im:
            images.append(preprocess_image(im))
    widths = [im.shape[-1] for im in images]
    batch = torch.ones(len(paths), 1, IMAGE_HEIGHT, max(widths))
    for i, (im, width) in enumerate(zip(images, widths)):
        batch[i, :, :, :width] = im
    lengths = torch.tensor(widths, dtype=torch.long) // WIDTH_STRIDE
    scores = net(batch.to(device), lengths)
    return [normalize_text(t) for t in decoder(scores, lengths, vocab)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image", type=Path, help="One cropped handwritten line")
    mode.add_argument("--dataset", type=Path, help="Extracted Gold root containing val/metadata.csv")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, vocab, decoder, cfg = load_model(args.weights, device)
    if args.image:
        print(read_lines([args.image], net, vocab, decoder, device)[0])
        return
    folder = args.dataset / "val"
    with (folder / "metadata.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 194 or len(set(r["file_name"] for r in rows)) != 194:
        raise ValueError("Expected the 194 unique Gold v1.0 validation lines.")
    preds = []
    size = cfg["batch_size"]
    for start in range(0, len(rows), size):
        paths = [folder / r["file_name"] for r in rows[start:start+size]]
        preds.extend(read_lines(paths, net, vocab, decoder, device))
    metrics = compute_metrics([r["text"] for r in rows], preds)
    print(json.dumps(metrics, indent=2))
    print(f"Validation CER {metrics['cer']:.3%}, WER {metrics['wer']:.3%}")


if __name__ == "__main__":
    main()
