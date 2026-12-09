# AI Text Detector (web)

A web page that runs my [LLM-Text-Detection](https://github.com/NatalTiger26/LLM-Text-Detection) model in the browser.
Paste text and it returns the model's estimated probability that a language model wrote it.

Nothing is sent to a server. The page downloads an int8-quantized ONNX copy of the model once (about 110 MB),
caches it, and runs it locally with [ONNX Runtime Web](https://onnxruntime.ai/).

## Model

- `bert-base-uncased` encoder, fine-tuned end to end
- MLP head on the [CLS] vector: 768 → 512 → 256 → 128 → 2, with batch norm and ReLU
- Input truncated to 400 tokens, so only about the first 300 words are read
- Class 1 = AI-generated

Training data, training code and evaluation notebooks are in the
[LLM-Text-Detection](https://github.com/NatalTiger26/LLM-Text-Detection) repository.

## Limitations

The model scores very highly on its own validation split but reached only 67.3% accuracy
on a separate corpus it was not trained on. It flags a lot of human writing as AI.
The page states this, and it shows a probability rather than a verdict. It should not be used on its own to judge anyone's work.

## Adding or updating the model

The trained weights are not stored in the training repository. They are the `checkpoint.pth`
file saved by `BERT Model finetuning.ipynb`.

```bash
pip install -r tools/requirements.txt
python tools/export_model.py --checkpoint path/to/checkpoint.pth
git add model/
git commit -m "Add trained model"
git push
```

The script rebuilds the architecture, loads the checkpoint, exports it to ONNX, quantizes it to int8,
checks that the quantized model agrees with PyTorch, and writes `model/` with:

- `model.int8.onnx.part0`, `part1`, ...: the model split into pieces under GitHub's 100 MB file limit
- `manifest.json`: piece list, SHA-256 checksum, and the validation metrics stored in the checkpoint
- `tokenizer.json`, `tokenizer_config.json`: the bert-base-uncased tokenizer

For a pipeline test without the checkpoint, `--random-weights` builds a model with random weights.
The page then shows a warning banner. Do not commit that model.

## Run locally

```bash
python -m http.server 8000
# open http://localhost:8000
```

## Layout

```
index.html            page
assets/app.js         tokenization, model download and caching, inference
assets/style.css      styles
tools/export_model.py checkpoint.pth -> model/ (ONNX, int8, chunked)
model/                exported model files (added after export)
```
