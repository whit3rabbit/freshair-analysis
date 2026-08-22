# Dependency-free inference for the Fresh Air policy model (numpy only).
# Usage:
#     from numpy_model import PolicyPredictor
#     p = PolicyPredictor("model/")          # dir containing weights.npz + meta.json
#     card = p.predict(tab_raw, traj_raw)    # tab: (n_tab,) float32, traj: (10,28) float32
import json, os
import numpy as np

def _sig(x): return 1.0 / (1.0 + np.exp(-x))
def _softmax(x):
    e = np.exp(x - x.max()); return e / e.sum()

class PolicyPredictor:
    def __init__(self, model_dir):
        self.w = dict(np.load(os.path.join(model_dir, "weights.npz")))
        with open(os.path.join(model_dir, "meta.json")) as f:
            self.meta = json.load(f)
        self.mu  = np.asarray(self.meta["tab_mu"], dtype=np.float32)
        self.sd  = np.asarray(self.meta["tab_sd"], dtype=np.float32)
        self.tmu = np.asarray(self.meta["traj_mu"], dtype=np.float32)
        self.tsd = np.asarray(self.meta["traj_sd"], dtype=np.float32)

    def _gru(self, x):                      # x: (T, 28) -> (H,) ; PyTorch gate order r,z,n
        Wi, Wh = self.w["gru.weight_ih_l0"], self.w["gru.weight_hh_l0"]
        bi, bh = self.w["gru.bias_ih_l0"], self.w["gru.bias_hh_l0"]
        H = Wh.shape[1]
        h = np.zeros(H, dtype=np.float32)
        for t in range(x.shape[0]):
            gi = Wi @ x[t] + bi
            gh = Wh @ h + bh
            r = _sig(gi[:H] + gh[:H])
            z = _sig(gi[H:2*H] + gh[H:2*H])
            n = np.tanh(gi[2*H:] + r * gh[2*H:])
            h = (1 - z) * n + z * h
        return h

    def _lin(self, name, x):
        return self.w[f"{name}.weight"] @ x + self.w[f"{name}.bias"]

    def forward(self, tab_raw, traj_raw):
        tab  = (np.asarray(tab_raw, dtype=np.float32) - self.mu) / self.sd
        traj = (np.asarray(traj_raw, dtype=np.float32) - self.tmu) / self.tsd
        z = np.concatenate([tab, self._gru(traj)])
        z = np.maximum(self._lin("trunk.0", z), 0.0)     # dropout = identity at inference
        z = np.maximum(self._lin("trunk.3", z), 0.0)
        return dict(role=self._lin("role", z), flags=self._lin("flags", z),
                    band=self._lin("band", z), da=self._lin("da", z),
                    nval=float(self._lin("nval", z)[0]),
                    nheavy=float(self._lin("nheavy", z)[0]), nband=self._lin("nband", z))

    def predict(self, tab_raw, traj_raw):
        o = self.forward(tab_raw, traj_raw)
        m = self.meta
        role_p = _softmax(o["role"]); band_p = _softmax(o["band"])
        da_p = _softmax(o["da"]); nband_p = _softmax(o["nband"])
        flags_p = _sig(o["flags"])
        return {
            "role": {r: round(float(p), 3) for r, p in
                     sorted(zip(m["roles"], role_p), key=lambda t: -t[1])},
            "flags": {n: {"p": round(float(p), 3), "fire": bool(p >= t)}
                      for n, p, t in zip(m["flag_names"], flags_p, m["flag_thresholds"])},
            "length_band": m["band_labels"][int(band_p.argmax())],
            "length_band_p": {b: round(float(p), 3) for b, p in zip(m["band_labels"], band_p)},
            "da_fractions": {d: round(float(p), 3) for d, p in zip(m["da_cats"], da_p)},
            "forecast": {"next_valence": round(o["nval"], 3),
                         "next_heavy_p": round(float(_sig(o["nheavy"])), 3),
                         "next_band": m["band_labels"][int(nband_p.argmax())]},
        }
