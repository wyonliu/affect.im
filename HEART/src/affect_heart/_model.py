"""Inference components shared by the frozen HEART-Mini releases."""

import mlx.core as mx
import numpy as np
from mlx_lm.utils import load_model
from tokenizers import Tokenizer
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import KVCache

HEADS = dict(commitment="keep update clarify casual".split(), timing="proactive silent_wait defer".split(),
             brake="allow confirm block".split(), route="edge_handle cloud_escalate open_explore".split())

PREFIX = ("你是用户设备上的个人决策助手。阅读历史背景与用户当前的话，尊重明确的决定、安静和暂缓的意愿，"
          "区分本地查看、外部操作与开放探索。判断最新意图。\n")
class Backbone:
    def __init__(self, path):
        self.model, _ = load_model(path, lazy=True)
        self.tokenizer = Tokenizer.from_file(str(path/"tokenizer.json"))
        self.net = self.model.model
        if len(self.net.layers) != 24:
            raise ValueError("expected Qwen3.5-0.8B with 24 layers")
        self.prefix = self.encode(PREFIX)
        self.snapshot = self.model.make_cache()[:16]
        self.forward(mx.array([self.prefix]), 16, self.snapshot)
        for layer in self.snapshot:
            if isinstance(layer, KVCache):
                layer.keys, layer.values = layer.keys_and_values()
            mx.eval(layer.state)

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def clone(self, depth):
        # New containers on every request. KVCache can write its allocated buffers
        # in place, so force new compact tensors; recurrent arrays are replaced by layer code.
        layers = self.model.make_cache()[:depth]
        for dest, src in zip(layers, self.snapshot):
            if isinstance(src, KVCache):
                dest.keys, dest.values = mx.array(src.keys), mx.array(src.values)
                dest.offset = src.offset
            else:
                dest.state = (list(src.cache), None, None)
        return layers

    def forward(self, ids, depth, cache=None, takes=()):
        h = self.net.embed_tokens(ids)
        layers = cache if cache is not None else [None]*depth
        fa = create_attention_mask(h, layers[self.net.fa_idx])
        ssm = create_ssm_mask(h, layers[self.net.ssm_idx])
        hidden = {}
        for idx, (layer, state) in enumerate(zip(self.net.layers[:depth], layers), 1):
            h = layer(h, mask=ssm if layer.is_linear else fa, cache=state)
            if idx in takes:
                hidden[idx] = h
        return hidden

class Encoder(Backbone):
    def pool(self, texts, cached=False, projection=None):
        if cached and len(texts) != 1:
            raise ValueError("one cached request at a time")
        prefix = [] if cached else self.prefix
        seq, spans = [], []
        for text in texts:
            ctx, sep, utt = text.strip().rpartition("\n")
            c, u = self.encode(ctx + sep), self.encode(utt)
            if not u:
                raise ValueError("empty utterance")
            seq.append(prefix + c + u)
            spans.append((len(prefix), len(prefix) + len(c), len(seq[-1])))
        width = max(map(len, seq))
        ids = mx.array([s + [0] * (width - len(s)) for s in seq])
        cache = self.clone(16) if cached else None
        h = self.net.norm(self.forward(ids, 16, cache, [16])[16]).astype(mx.float32)
        pooled = []
        for i, (a, b, e) in enumerate(spans):
            last = h[i, e-1]
            mean_u = h[i, b:e].mean(0)
            if a < b:
                c = h[i, a:b]
                mean_c, max_c = c.mean(0), c.max(0)
                attention = mx.softmax((c @ last) * (last.size ** -.5))
                aligned = attention @ c
            else:
                mean_c = max_c = aligned = mx.zeros_like(last)
            channels = mx.stack([mean_u, last, mean_c, max_c, aligned, last-mean_c, last-aligned, last*aligned])
            channels /= mx.maximum(mx.linalg.norm(channels, axis=1, keepdims=True), 1e-8)
            pooled.append(channels.reshape(-1))
        features = mx.stack(pooled)
        if projection is not None:
            matrix, bias = projection
            return np.array(mx.addmm(bias, features, matrix)), len(u)
        return np.array(features)


