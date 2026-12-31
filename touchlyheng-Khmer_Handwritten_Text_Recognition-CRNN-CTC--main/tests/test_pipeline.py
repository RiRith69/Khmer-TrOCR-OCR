"""Small offline checks with invented inputs. No course data or download required."""
import csv
import io
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
import evaluate as ev
import export_submission as sub


class TestPipeline(unittest.TestCase):
    def test_metrics(self):
        self.assertEqual(ev.compute_metrics(["é"], ["e\u0301"])["cer"], 0)
        self.assertEqual(ev.compute_metrics(["កខគឃង"], ["កខគឃ"])["cer"], 0.2)
        self.assertEqual(ev.compute_metrics(["abc def"], ["abcdef"])["wer"], 1)
        self.assertEqual(ev.compute_metrics(["កខ", "ក"], ["ក", "ក"])["cer"], 1/3)

    def test_ctc(self):
        self.assertEqual(ev.prefix_beam([[0, 1], [0, 1]], ["ក"]), "ក")
        self.assertEqual(ev.prefix_beam([[0, 1], [1, 0], [0, 1]], ["ក"]), "កក")
        self.assertEqual(ev.prefix_beam([[.6, .4], [.6, .4]], ["ក"]), "ក")
        scores = torch.tensor([[[0.,1.]], [[0.,1.]], [[1.,0.]], [[0.,1.]]])
        self.assertEqual(ev.greedy_decode(scores, torch.tensor([4]), ["ក"]), ["កក"])

    def test_export_unicode(self):
        rows = [("A.png", 'ក, "ក" '), ("B.png", ""), ("C.png", "NA")]
        data = sub.export_csv(rows).decode("utf-8-sig")
        self.assertEqual(list(csv.reader(io.StringIO(data))),
                         [["line_id","predicted_text"]] + [list(x) for x in rows])

    def test_reject_wrong_ids(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "example.csv"
            p.write_text("file_name,reference,prediction\n" + "x.png,a,a\n"*217)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                sub.read_results(p)
            p.write_text("file_name,reference,prediction\n" +
                         "".join(f"x{i}.png,a,a\n" for i in range(217)))
            with self.assertRaisesRegex(ValueError, "filename list"):
                sub.read_results(p)

    def test_architecture_and_inference(self):
        torch.set_num_threads(2)
        net = ev.KhmerCRNN(157).eval()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 4685917)
        with torch.inference_mode():
            scores = net(torch.ones(2, 1, 64, 80), torch.tensor([20, 12]))
            self.assertEqual(tuple(scores.shape), (20, 2, 157))
            self.assertTrue(torch.isfinite(scores).all())
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            config = dict(image_height=64, width_stride=4, hidden_size=192, dropout=.2)
            # Random state and artificial vocabulary check shape and serialization only.
            torch.save(dict(model=net.state_dict(), vocab=[chr(0x1780+i) for i in range(156)],
                            decoder=ev.BEAM, beam_width=10, config=config), d/"model.pt")
            args = ev.load_model(d/"model.pt", torch.device("cpu"))[:3]
            Image.new("L", (71, 64), color=255).save(d/"line.png")
            self.assertEqual(len(ev.read_lines([d/"line.png"], *args, torch.device("cpu"))), 1)


if __name__ == "__main__":
    unittest.main()
