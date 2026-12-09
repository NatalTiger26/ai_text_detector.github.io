"""Export the LLM-Text-Detection model so the website can run it in the browser.

Source model: https://github.com/NatalTiger26/LLM-Text-Detection
(bert-base-uncased encoder + 4-layer MLP head on the [CLS] vector, 2 classes,
class 1 = AI-generated, inputs truncated to 400 tokens).

What this script does:
  1. Rebuilds the exact CombinedModel architecture from the training notebook.
  2. Loads checkpoint.pth (the file saved by "BERT Model finetuning.ipynb").
  3. Exports it to ONNX, then quantizes weights to int8 (about 4x smaller).
  4. Checks that PyTorch, ONNX fp32 and ONNX int8 agree on test inputs.
  5. Splits the int8 model into chunks under GitHub's 100 MB file limit and
     writes model/manifest.json, which the web page reads.
  6. Saves the bert-base-uncased tokenizer files next to the model.

Usage:
  pip install -r tools/requirements.txt
  python tools/export_model.py --checkpoint path/to/checkpoint.pth

  # Pipeline test with random weights (no checkpoint needed):
  python tools/export_model.py --random-weights --tokenizer-dir some/dir
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import BertConfig, BertModel

MAX_LEN = 400  # MAX_LEN in the training notebook
REPO_ROOT = Path(__file__).resolve().parent.parent


# ---- Architecture: copied from "BERT Model finetuning.ipynb" -------------
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim1, hidden_dim2, hidden_dim3, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.fc3 = nn.Linear(hidden_dim2, hidden_dim3)
        self.fc4 = nn.Linear(hidden_dim3, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.batchnorm1 = nn.BatchNorm1d(hidden_dim1)
        self.batchnorm2 = nn.BatchNorm1d(hidden_dim2)
        self.batchnorm3 = nn.BatchNorm1d(hidden_dim3)

    def forward(self, x):
        x = self.relu(self.batchnorm1(self.fc1(x)))
        x = self.relu(self.batchnorm2(self.fc2(x)))
        x = self.relu(self.batchnorm3(self.fc3(x)))
        return self.fc4(x)


class CombinedModel(nn.Module):
    def __init__(self, bert_model, mlp):
        super().__init__()
        self.bert = bert_model
        self.mlp = mlp

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids, attention_mask=attention_mask)
        return self.mlp(outputs.last_hidden_state[:, 0, :])
# --------------------------------------------------------------------------


def build_model() -> CombinedModel:
    # BertConfig() defaults are exactly bert-base-uncased (30522 vocab, 12 layers, 768 hidden).
    bert = BertModel(BertConfig(attn_implementation="eager"))
    mlp = MLP(768, 512, 256, 128, 2)
    return CombinedModel(bert, mlp)


def load_checkpoint(model: CombinedModel, path: Path) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    # Older transformers versions stored this buffer. It is recomputed, so drop it.
    state = {k: v for k, v in state.items() if not k.endswith("embeddings.position_ids")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        sys.exit(f"Checkpoint does not match the architecture.\n"
                 f"Missing keys: {missing[:10]}\nUnexpected keys: {unexpected[:10]}")
    meta = {}
    for key in ["epoch", "val_acc", "val_roc_auc", "val_precision", "val_recall", "val_f1"]:
        if key in ckpt:
            val = ckpt[key]
            if isinstance(val, (list, tuple)):  # per-epoch history: keep the last (saved) epoch
                val = val[-1]
            val = val.item() if hasattr(val, "item") else val
            meta[key] = float(val) if isinstance(val, (int, float)) else val
    return meta


def export_onnx(model: CombinedModel, path: Path) -> None:
    ids = torch.ones(1, MAX_LEN, dtype=torch.long)
    mask = torch.ones(1, MAX_LEN, dtype=torch.long)
    torch.onnx.export(
        model, (ids, mask), str(path),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                      "attention_mask": {0: "batch", 1: "seq"},
                      "logits": {0: "batch"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )


def quantize(src: Path, dst: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QUInt8,
                     op_types_to_quantize=["MatMul", "Gather"])


def softmax_p1(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e[:, 1] / e.sum(axis=1)


def parity_check(model, fp32_path: Path, int8_path: Path, seed: int = 0) -> dict:
    import onnxruntime as ort
    rng = np.random.default_rng(seed)
    batch = []
    for length in [8, 32, 64, 128, 400, 300, 20, 400]:
        ids = np.zeros(MAX_LEN, dtype=np.int64)
        ids[0], ids[length - 1] = 101, 102  # [CLS] ... [SEP]
        ids[1:length - 1] = rng.integers(1000, 30000, length - 2)
        mask = (np.arange(MAX_LEN) < length).astype(np.int64)
        batch.append((ids, mask))
    ids = np.stack([b[0] for b in batch])
    mask = np.stack([b[1] for b in batch])
    with torch.no_grad():
        p_torch = softmax_p1(model(torch.from_numpy(ids), torch.from_numpy(mask)).numpy())
    out = {}
    for name, path in [("onnx_fp32", fp32_path), ("onnx_int8", int8_path)]:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        p = softmax_p1(sess.run(None, {"input_ids": ids, "attention_mask": mask})[0])
        out[name] = {"max_abs_diff_prob": float(np.abs(p - p_torch).max()),
                     "label_agreement": float(((p >= 0.5) == (p_torch >= 0.5)).mean())}
    return out


def split_file(path: Path, out_dir: Path, chunk_mb: int) -> list[dict]:
    data = path.read_bytes()
    size = chunk_mb * 1024 * 1024
    parts = []
    for i in range(math.ceil(len(data) / size)):
        chunk = data[i * size:(i + 1) * size]
        name = f"model.int8.onnx.part{i}"
        (out_dir / name).write_bytes(chunk)
        parts.append({"file": name, "bytes": len(chunk)})
    return parts


def save_tokenizer(out_dir: Path, tokenizer_dir: str | None) -> None:
    from transformers import AutoTokenizer
    src = tokenizer_dir or "bert-base-uncased"
    tok = AutoTokenizer.from_pretrained(src, do_lower_case=True, use_fast=True)
    tok.model_max_length = MAX_LEN
    tok.save_pretrained(out_dir)
    for extra in ["vocab.txt", "special_tokens_map.json"]:
        (out_dir / extra).unlink(missing_ok=True)  # the browser only needs tokenizer.json + config
    ids = tok("The model generated this essay.")["input_ids"]
    if len(ids) < 4 or ids[0] == ids[1]:
        sys.exit(f"Tokenizer looks broken (ids {ids}). Check --tokenizer-dir.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, help="checkpoint.pth from the training notebook")
    ap.add_argument("--random-weights", action="store_true", help="pipeline test only, no real model")
    ap.add_argument("--tokenizer-dir", help="local tokenizer folder (default: download bert-base-uncased)")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "model")
    ap.add_argument("--chunk-mb", type=int, default=45)
    args = ap.parse_args()
    if not args.checkpoint and not args.random_weights:
        ap.error("give --checkpoint path/to/checkpoint.pth (or --random-weights for a pipeline test)")

    torch.manual_seed(0)
    model = build_model()
    meta = {} if args.random_weights else load_checkpoint(model, args.checkpoint)
    if args.random_weights:
        # Give BatchNorm non-trivial running stats so the test exercises them.
        for bn in [model.mlp.batchnorm1, model.mlp.batchnorm2, model.mlp.batchnorm3]:
            bn.running_mean.normal_(0, 0.1)
            bn.running_var.uniform_(0.5, 1.5)
    model.eval()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("model.int8.onnx.part*"):
        old.unlink()

    with tempfile.TemporaryDirectory() as tmp:
        fp32, int8 = Path(tmp) / "model.onnx", Path(tmp) / "model.int8.onnx"
        print("Exporting to ONNX...")
        export_onnx(model, fp32)
        print("Quantizing to int8...")
        quantize(fp32, int8)
        print("Checking PyTorch vs ONNX agreement...")
        parity = parity_check(model, fp32, int8)
        print(json.dumps(parity, indent=2))
        sha = hashlib.sha256(int8.read_bytes()).hexdigest()
        parts = split_file(int8, out, args.chunk_mb)

    save_tokenizer(out, args.tokenizer_dir)

    manifest = {
        "is_test_model": bool(args.random_weights),
        "exported": date.today().isoformat(),
        "max_length": MAX_LEN,
        "labels": {"0": "human", "1": "ai"},
        "sha256": sha,
        "total_bytes": sum(p["bytes"] for p in parts),
        "parts": parts,
        "checkpoint_metrics": meta,
        "parity_check": parity,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    mb = manifest["total_bytes"] / 1e6
    print(f"Wrote {len(parts)} chunk(s), {mb:.1f} MB total, to {out}")
    if args.random_weights:
        print("NOTE: random weights. The site will show a test-model warning.")


if __name__ == "__main__":
    main()
