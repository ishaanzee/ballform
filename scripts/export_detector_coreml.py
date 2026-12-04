"""The basketball detector as a Core ML fp16 program at one input size, for the Neural Engine.

Two steps, because the weights are read with the MLX port's loader (project environment) and the
conversion needs coremltools and a torch it supports (a separate environment; the project's is
not changed):

    # 1. weights, position grid and anchors for the size -> npz    (project venv, PYTHONPATH=<kernelopt-varres>)
    python scripts/export_detector_coreml.py dump --model DETECTOR.onnx --size 640x384 --out weights.npz
    # 2. npz -> compiled Core ML program                           (venv with coremltools 9 and torch 2.7)
    python scripts/export_detector_coreml.py convert --weights weights.npz --size 640x384 --out DETECTOR-640x384-fp16.mlmodelc

The forward pass below mirrors fast_rfdetr/model.py op for op in plain torch (checked against the
ONNX file on the CPU: boxes within 1.1e-4, logits within 3.2e-4). Core ML plans every operation of
it for the Neural Engine except four shape operations (docs/performance.md, "a second detector
engine"). Run the result with BALLFORM_BALL_ENGINES and BALLFORM_BALL_COREML (app/basketball.py).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BB = "backbone.0.encoder.encoder."
LAYER = BB + "encoder.layer.{}."
PROJ = "backbone.0.projector.stages.0."
DEC = "transformer.decoder."
FULL_ATTN = (3, 6, 9)
TAPS = (2, 5, 8, 11)
C, HEADS, D, CA_HEADS, CA_POINTS, SA_HEADS = 384, 6, 256, 16, 2, 8


class Weights:
    def __init__(self, path, grid):
        raw = np.load(path)
        self.eps = {k[5:]: float(raw[k].reshape(())) for k in raw.files if k.startswith("_eps.")}
        self.p = {}
        for k in raw.files:
            if k.startswith("_eps."):
                continue
            v = raw[k]
            if k.endswith("self_attn.out_proj.weight"):
                v = v.T
            self.p[k] = torch.from_numpy(np.ascontiguousarray(v)).float()
        self.grid = grid
        key = f"{grid[0]}x{grid[1]}"
        self.pos, self.prop, self.valid = self.p["_pos." + key][None], self.p["_prop." + key], self.p["_valid." + key]

    def lin(self, x, key):
        y = x @ self.p[key + ".weight"]
        b = self.p.get(key + ".bias")
        return y if b is None else y + b

    def ln(self, x, key):
        return F.layer_norm(x, (int(x.shape[-1]),), self.p[key + ".weight"], self.p[key + ".bias"], self.eps[key + ".weight"])


class Backbone(torch.nn.Module):
    def __init__(self, w: Weights, attention="sdpa"):
        super().__init__()
        self.w, self.attention = w, attention

    def attn(self, q, k, v):
        if self.attention == "sdpa":
            return F.scaled_dot_product_attention(q, k, v)
        a = torch.softmax((q * (1 / math.sqrt(q.shape[-1]))) @ k.transpose(-1, -2), dim=-1)
        return a @ v

    def forward(self, x):
        """x [1, 3, H, W] normalized RGB -> memory [1, gh*gw, 256]."""
        w, p = self.w, self.w.p
        gh, gw = w.grid
        wh, ww = gh // 2, gw // 2
        conv = p[BB + "embeddings.patch_embeddings.projection.weight"].permute(0, 3, 1, 2)
        t = F.conv2d(x, conv, p[BB + "embeddings.patch_embeddings.projection.bias"], stride=16)   # [1,C,gh,gw]
        t = t.permute(0, 2, 3, 1) + w.pos
        t = t.reshape(1, 2, wh, 2, ww, C).permute(0, 1, 3, 2, 4, 5).reshape(4, wh * ww, C)
        cls = (p[BB + "embeddings.cls_token"][0, 0] + p[BB + "embeddings.position_embeddings"][0, 0]).reshape(1, 1, C)
        h = torch.cat([cls.expand(4, 1, C), t], dim=1)                                            # [4, L, C]
        L = wh * ww + 1
        feats = []
        for i in range(12):
            pre = LAYER.format(i)
            y = w.ln(h, pre + "norm1")
            n = 1 if i in FULL_ATTN else 4
            y = y.reshape(n, (4 // n) * L, C)
            q, k, v = (w.lin(y, pre + "attention.attention." + name).reshape(n, -1, HEADS, C // HEADS).transpose(1, 2)
                       for name in ("query", "key", "value"))
            o = self.attn(q, k, v).transpose(1, 2).reshape(4, L, C)
            h = h + w.lin(o, pre + "attention.output.dense") * p[pre + "layer_scale1.lambda1"]
            y = w.lin(w.ln(h, pre + "norm2"), pre + "mlp.fc1")
            y = w.lin(F.gelu(y), pre + "mlp.fc2")
            h = h + y * p[pre + "layer_scale2.lambda1"]
            if i in TAPS:
                f = w.ln(h, BB + "layernorm")[:, 1:]
                feats.append(f.reshape(1, 2, 2, wh, ww, C).permute(0, 5, 1, 3, 2, 4).reshape(1, C, gh, gw))
        pre = PROJ + "0."
        y = self.convx(torch.cat(feats, dim=1), pre + "cv1")
        parts = [y[:, :128], y[:, 128:]]
        for j in range(3):
            parts.append(self.convx(self.convx(parts[-1], pre + f"m.{j}.cv1"), pre + f"m.{j}.cv2"))
        y = self.convx(torch.cat(parts, dim=1), pre + "cv2")
        y = w.ln(y.permute(0, 2, 3, 1), PROJ + "1")
        return y.reshape(1, gh * gw, D)

    def convx(self, x, key):
        wt = self.w.p[key + ".conv.weight"].permute(0, 3, 1, 2)
        y = F.conv2d(x, wt, padding=int(wt.shape[-1]) // 2)
        y = self.w.ln(y.permute(0, 2, 3, 1), key + ".bn").permute(0, 3, 1, 2)
        return F.silu(y)


class Head(torch.nn.Module):
    def __init__(self, w: Weights):
        super().__init__()
        self.w = w

    def mlp3(self, x, key):
        w = self.w
        return w.lin(F.relu(w.lin(F.relu(w.lin(x, key + ".layers.0")), key + ".layers.1")), key + ".layers.2")

    def sine_embed(self, ref):
        dim_t = self.w.p["dim_t"]
        outs = []
        for c in (1, 0, 2, 3):
            v = (ref[..., c] * (2 * math.pi))[..., None] / dim_t
            outs.append(torch.stack([torch.sin(v[..., 0::2]), torch.cos(v[..., 1::2])], dim=-1).reshape(1, 300, 128))
        return torch.cat(outs, dim=-1)

    def self_attn(self, qk, v, key):
        w = self.w
        hd = D // SA_HEADS
        q = w.lin(qk, key + ".q").reshape(1, 300, SA_HEADS, hd).transpose(1, 2)
        k = w.lin(qk, key + ".k").reshape(1, 300, SA_HEADS, hd).transpose(1, 2)
        v = w.lin(v, key + ".v").reshape(1, 300, SA_HEADS, hd).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v)
        return w.lin(o.transpose(1, 2).reshape(1, 300, D), key + ".out_proj")

    def cross_attn(self, q, ref, memory, key):
        w = self.w
        gh, gw = w.grid
        off = w.lin(q, key + ".sampling_offsets").reshape(1, 300, CA_HEADS, CA_POINTS, 2)
        aw = torch.softmax(w.lin(q, key + ".attention_weights").reshape(1, 300, CA_HEADS, CA_POINTS), dim=-1)
        r = ref[:, :, None, None, :]
        loc = r[..., :2] + off / CA_POINTS * r[..., 2:] * 0.5                                    # [1,300,16,P,2]
        value = w.lin(memory, key + ".value_proj").reshape(1, gh * gw, CA_HEADS, D // CA_HEADS)
        value = value.permute(0, 2, 3, 1).reshape(CA_HEADS, D // CA_HEADS, gh, gw)
        grid = (2 * loc - 1).permute(0, 2, 1, 3, 4).reshape(CA_HEADS, 300, CA_POINTS, 2)
        s = F.grid_sample(value, grid, mode="bilinear", padding_mode="zeros", align_corners=False)  # [16,16,300,P]
        o = (s * aw.permute(0, 2, 1, 3).reshape(CA_HEADS, 1, 300, CA_POINTS)).sum(-1)               # [16,16,300]
        return w.lin(o.permute(2, 0, 1).reshape(1, 300, D), key + ".output_proj")

    def forward(self, memory):
        w, p = self.w, self.w.p
        om = memory * w.valid
        om = w.ln(w.lin(om, "transformer.enc_output.0"), "transformer.enc_output_norm.0")
        scores = w.lin(om, "transformer.enc_out_class_embed.0").max(dim=-1).values               # [1, N]
        delta = self.mlp3(om, "transformer.enc_out_bbox_embed.0")
        prop = w.prop
        coord = torch.cat([delta[..., :2] * prop[:, 2:] + prop[:, :2], torch.exp(delta[..., 2:]) * prop[:, 2:]], -1)
        idx = torch.topk(scores, 300, dim=-1).indices
        ts = torch.gather(coord, 1, idx[..., None].expand(1, 300, 4))
        rp = p["refpoint_embed"]
        ref = torch.cat([rp[:, :2] * ts[..., 2:] + ts[..., :2], torch.exp(rp[:, 2:]) * ts[..., 2:]], -1)
        emb = self.sine_embed(ref)
        qpos = w.lin(F.relu(w.lin(emb, DEC + "ref_point_head.layers.0")), DEC + "ref_point_head.layers.1")
        tgt = p["query_feat"][None]
        for i in range(4):
            pre = DEC + f"layers.{i}."
            tgt = w.ln(tgt + self.self_attn(tgt + qpos, tgt, pre + "self_attn"), pre + "norm1")
            tgt = w.ln(tgt + self.cross_attn(tgt + qpos, ref, memory, pre + "cross_attn"), pre + "norm2")
            tgt = w.ln(tgt + w.lin(F.relu(w.lin(tgt, pre + "linear1")), pre + "linear2"), pre + "norm3")
        hs = w.ln(tgt, DEC + "norm")
        logits = w.lin(hs, "class_embed")
        delta = self.mlp3(hs, "bbox_embed")
        boxes = torch.cat([delta[..., :2] * ref[..., 2:] + ref[..., :2], torch.exp(delta[..., 2:]) * ref[..., 2:]], -1)
        return boxes, logits


class Full(torch.nn.Module):
    def __init__(self, w: Weights, attention="sdpa"):
        super().__init__()
        self.backbone, self.head = Backbone(w, attention), Head(w)

    def forward(self, x):
        return self.head(self.backbone(x))


def dump(args):
    from fast_rfdetr.detector import load_weights
    from fast_rfdetr.posembed import resize_pos_embed
    from fast_rfdetr.weights import _proposals
    width, height = (int(v) for v in args.size.split("x"))
    gh, gw = height // 16, width // 16
    w = load_weights(args.model)
    pos = np.asarray(w[BB + "embeddings.position_embeddings"], np.float32)[0, 1:]
    side = math.isqrt(pos.shape[0])
    pos = pos.reshape(side, side, C)
    w[f"_pos.{gh}x{gw}"] = pos if (gh, gw) == (side, side) else resize_pos_embed(pos, gh, gw)
    anchors = _proposals(gh, gw)
    w[f"_prop.{gh}x{gw}"], w[f"_valid.{gh}x{gw}"] = anchors["proposals"], anchors["proposal_valid"]
    np.savez(args.out, **w)
    print("saved", args.out)


def convert(args):
    import coremltools as ct
    out = Path(args.out)
    if out.is_symlink() or out.exists():
        raise SystemExit(f"{out} exists; not overwriting")
    width, height = (int(v) for v in args.size.split("x"))
    model = Full(Weights(args.weights, (height // 16, width // 16))).eval()
    example = torch.randn(1, 3, height, width)
    with torch.no_grad():
        traced = torch.jit.trace(model, example, check_trace=False)
    program = ct.convert(traced, inputs=[ct.TensorType(name="image", shape=example.shape)],
                         outputs=[ct.TensorType(name="boxes"), ct.TensorType(name="logits")],
                         convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                         compute_precision=ct.precision.FLOAT16)
    package = out.with_suffix(".mlpackage")
    program.save(str(package))
    if out.suffix == ".mlmodelc":
        import shutil
        ct.utils.compile_model(str(package), str(out))
        shutil.rmtree(package)
    print("saved", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    p = sub.add_parser("dump")
    p.add_argument("--model", required=True)
    p.add_argument("--size", required=True, help="WIDTHxHEIGHT, multiples of 32")
    p.add_argument("--out", required=True)
    p.set_defaults(run=dump)
    p = sub.add_parser("convert")
    p.add_argument("--weights", required=True)
    p.add_argument("--size", required=True)
    p.add_argument("--out", required=True, help=".mlmodelc (compiled) or .mlpackage")
    p.set_defaults(run=convert)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
