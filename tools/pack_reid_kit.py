"""Pack everything the Colab notebook needs into ONE zip (upload it to My Drive/Badminton):

    python tools/pack_reid_kit.py [--crops badminton_data/reid] [--eval badminton_data/reid_eval]
                                  [--reid weights/yolo26n-reid.onnx] [--out badminton_data/reid_kit.zip]

Contents: reid_finetune.py, onnx_torch.py, reid_metrics.py, yolo26n-reid.onnx, crops/ (jpg + *.meta.json from
tools/harvest_reid.py) and eval_crops/ (the hand-labelled evaluation crops from tools/eval_reid.py).
"""
import argparse
import os
import zipfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--crops", default=os.path.join(ROOT, "badminton_data", "reid"))
    p.add_argument("--eval", default=os.path.join(ROOT, "badminton_data", "reid_eval"))
    p.add_argument("--reid", default=os.path.join(ROOT, "weights", "yolo26n-reid.onnx"))
    p.add_argument("--out", default=os.path.join(ROOT, "badminton_data", "reid_kit.zip"))
    a = p.parse_args(argv)
    code = [(os.path.join(ROOT, "training", "reid_finetune.py"), "reid_finetune.py"),
            (os.path.join(ROOT, "badminton_analytics", "onnx_torch.py"), "onnx_torch.py"),
            (os.path.join(ROOT, "badminton_analytics", "reid_metrics.py"), "reid_metrics.py"),
            (a.reid, "yolo26n-reid.onnx")]
    n = 0
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_STORED) as z:
        for src, dst in code:
            z.write(src, dst)
        for root, _, files in os.walk(a.crops):
            for f in files:
                if f.endswith((".jpg", ".meta.json")):
                    z.write(os.path.join(root, f), "crops/" + os.path.relpath(os.path.join(root, f), a.crops).replace("\\", "/"))
                    n += f.endswith(".jpg")
        if os.path.isdir(a.eval):
            for f in os.listdir(a.eval):
                if f.endswith(".npz"):
                    z.write(os.path.join(a.eval, f), "eval_crops/" + f)
    print(f"wrote {a.out}: {n} crops, {os.path.getsize(a.out) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
