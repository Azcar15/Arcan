"""Measure a weight-sharing first-pass draft head on real native Inkling activations."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from run_inkling import DEFAULT_MODEL, GGUF_SOURCE, VOCAB, WIDTH


def readout(model, tokens, layers):
    from gguf.quants import dequantize

    tensors = {tensor.name: tensor for tensor in model.tensors}
    embedding = tensors["token_embd.weight"]
    head = tensors["output.weight"]
    embedding_norm = tensors["token_embd_norm.weight"].data
    norm = tensors["output_norm.weight"].data
    query = tensors["output_res_query.weight"].data
    e = dequantize(embedding.data[tokens], embedding.tensor_type)

    def rms(value):
        return value / np.sqrt(np.mean(value ** 2, axis=-1, keepdims=True) + np.float32(1e-6))

    # At physical layer 17, the retained rows are the normalized embedding
    # and the end of the prelude and first core block. The fourth is current.
    read = np.stack((rms(e) * embedding_norm, layers[:, 5], layers[:, 11], layers[:, 17]), axis=1)
    read = rms(read)
    scores = read @ query / np.float32(np.sqrt(WIDTH))
    p = np.exp(scores - scores.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    context = (read * p[..., None]).sum(axis=1)
    hidden = rms(context) * norm
    # Stream the Q8_0 head to keep the CPU probe memory bounded.
    logits = np.empty((len(tokens), VOCAB), np.float32)
    for begin in range(0, VOCAB, 4096):
        end = min(begin + 4096, VOCAB)
        part = dequantize(head.data[begin:end], head.tensor_type)
        logits[:, begin:end] = hidden @ part.T
    return logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--gguf-source", type=Path, default=GGUF_SOURCE)
    args = parser.parse_args()
    if args.model is None:
        parser.error("pass --model <path/to/Inkling-2-Mini-IQ4_NL.gguf> or set INKLING_MODEL")
    if args.gguf_source is not None and args.gguf_source.is_dir():
        sys.path.insert(0, str(args.gguf_source))
    from gguf import GGUFReader

    model = GGUFReader(args.model, mode="r")
    tokens, layer_rows, targets, labels = [], [], [], []
    for path in args.captures:
        with np.load(path) as capture:
            selected, layers = capture["selected"], capture["traces"]
            if len(layers) != len(selected):
                raise ValueError("requires a capture with --trace")
            labels.extend({"capture": path.stem, "position": int(pos)} for pos in selected)
            tokens.extend(capture["tokens"][selected])
            targets.extend(capture["logits"].argmax(axis=1))
            layer_rows.extend(layers)
    logits = readout(model, np.asarray(tokens), np.stack(layer_rows))
    primary = logits.argmax(axis=1)
    target_values = logits[np.arange(len(tokens)), targets]
    ranks = (logits > target_values[:, None]).sum(axis=1) + 1
    print(json.dumps({
        "positions": len(tokens),
        "matching_top1": int(np.sum(primary == targets)),
        "target_in_draft_top8": int(np.sum(ranks <= 8)),
        "median_target_rank": float(np.median(ranks)),
        "rows": [dict(label, draft=int(draft), target=int(target), rank=int(rank))
                 for label, draft, target, rank in zip(labels, primary, targets, ranks)],
    }, indent=2))


if __name__ == "__main__":
    main()

