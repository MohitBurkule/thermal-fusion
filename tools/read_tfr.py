#!/usr/bin/env python3
"""Read Thermal Fusion .tfr files (raw per-pixel temperatures written by the app).

    python read_tfr.py file.tfr            # print metadata + frame stats
    from read_tfr import read_tfr; meta, ts, celsius = read_tfr('x.tfr')   # celsius: (N, H, W) float32

Format: b'TFR1' | u32 json_len | json | N x (i64 timestamp_ns | u16[H*W] codes), little-endian; C = code/64 - 50.
"""
import json, struct, sys
import numpy as np


def read_tfr(path):
    d = open(path, 'rb').read()
    assert d[:4] == b'TFR1', 'not a .tfr file'
    n = struct.unpack_from('<I', d, 4)[0]
    meta = json.loads(d[8:8 + n]); w, h = meta['width'], meta['height']
    rec = 8 + w * h * 2; body = d[8 + n:]; cnt = len(body) // rec
    ts = np.array([struct.unpack_from('<q', body, i * rec)[0] for i in range(cnt)], np.int64)
    codes = np.stack([np.frombuffer(body, '<u2', w * h, i * rec + 8) for i in range(cnt)]).reshape(cnt, h, w)
    return meta, ts, codes.astype(np.float32) / 64.0 - 50.0


if __name__ == '__main__':
    meta, ts, c = read_tfr(sys.argv[1])
    print(json.dumps(meta, indent=1))
    print(f'{len(ts)} frames, {c.shape[2]}x{c.shape[1]}, {c.min():.2f}..{c.max():.2f} °C')
    if len(ts) > 1: print(f'{(len(ts) - 1) / ((ts[-1] - ts[0]) / 1e9):.1f} fps')
