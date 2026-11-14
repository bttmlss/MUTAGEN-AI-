#!/usr/bin/env python3
"""MutatorNet: a separate neural net that creates the mutation.

The arena used to mutate the current net (EditPolicy) by adding random
Gaussian noise straight to its weights. Adrian's direction (2026-11-09):
a SEPARATE neural net should create the mutation, and the current net
should be left out of the mutation process for now.

So this net's job is to produce the weight delta. It does not predict,
it does not train on the loop, and it never touches the current net's
weights except by handing over a delta. The current net is the patient:
it receives the delta, and it still trains by REINFORCE during its own
evaluation run, but it never gets random noise directly and it never
generates its own mutation.

Design (Muse's calls):
- Input: a fresh random latent vector (dim 32) plus a small summary of
  the target net — one number per target weight array, its std — so the
  mutator can condition on what it is mutating. Input dim = 32 + n_arrays.
- One hidden layer (64 units, tanh). The output is a linear map from
  that small hidden layer, so the delta the mutator produces is a
  COORDINATED pattern across all the target weights (they move together
  in a structured way), not independent per-weight noise. That is the
  real difference from the old random-noise mutation.
- Output: a flat delta the same size as the target net's flattened
  weights (9,608 numbers for the EditPolicy), reshaped into the target
  weight arrays. The raw output is roughly unit-scale; the caller
  multiplies by SCALE (default 0.1) when applying it, so the mutator
  decides the SHAPE of the mutation and the scale knob controls how big
  it is. 0.1 matches the old random-noise magnitude.
- The mutator's own weights are the thing the arena evolves. They are
  just numbers the arena can mutate (by Gaussian noise) and select on.
  The mutator starts randomly initialized, so at first its deltas are
  structured-but-random; as the arena selects mutators whose deltas
  produce better nets, the mutation itself becomes learned.

Honest limit: the mutator has ~627k weights (the output layer is
64 x 9,608) and the arena only has a few members and generations with
a noisy fitness signal. Evolving a net that big by random noise and
selection is a slow, weak search. At first it will behave like
structured noise. That is expected, not a bug.
"""
import numpy as np


class MutatorNet:
    """A small MLP that maps a latent vector (+ a target summary) to a
    weight delta for a target net."""

    def __init__(self, target_shapes, latent_dim=32, hidden=64, seed=0,
                 scale=0.1):
        """target_shapes: list of (key, shape) for the target net's
        weight arrays, in a fixed order. latent_dim: size of the random
        latent vector. hidden: hidden units. scale: the magnitude the
        caller multiplies the raw output by when applying the delta."""
        self.target_shapes = list(target_shapes)
        self.target_sizes = [int(np.prod(s)) for _, s in self.target_shapes]
        self.target_total = int(sum(self.target_sizes))
        self.latent_dim = int(latent_dim)
        self.n_summary = len(self.target_shapes)
        self.in_dim = self.latent_dim + self.n_summary
        self.hidden = int(hidden)
        self.scale = float(scale)
        rng = np.random.default_rng(seed)
        # Input -> hidden: small Gaussian, like the EditPolicy init.
        self.W1 = rng.normal(0.0, 0.1, size=(self.in_dim, self.hidden))
        self.b1 = np.zeros(self.hidden)
        # Hidden -> output: std 0.2 makes the raw output roughly
        # unit-scale (sqrt(hidden) * tanh_std * 0.2 ~ 1.0), so the
        # caller scaling by `scale` sets the mutation magnitude.
        self.W2 = rng.normal(0.0, 0.2, size=(self.hidden, self.target_total))
        self.b2 = np.zeros(self.target_total)

    # ------------------------------------------------------------------ I/O
    def forward(self, latent, summary):
        """latent: (latent_dim,) random vector. summary: (n_summary,)
        per-array stds of the target net. Returns a dict {key: delta}
        with each delta shaped like its target array (raw output,
        NOT yet multiplied by self.scale)."""
        x = np.concatenate([np.asarray(latent, dtype=float),
                            np.asarray(summary, dtype=float)])
        h = np.tanh(x @ self.W1 + self.b1)
        flat = h @ self.W2 + self.b2
        out = {}
        i = 0
        for (key, shape), n in zip(self.target_shapes, self.target_sizes):
            out[key] = flat[i:i + n].reshape(shape).copy()
            i += n
        return out

    def mutate(self, target_weights, latent, summary):
        """Return a new target-weight dict: base weights plus this
        mutator's delta.

        CORRECTION (2026-11-09, Gemini's catch, verified by Muse): the
        raw delta is normalized PER ARRAY to the target scale
        (self.scale * ref), where ref is the array's explicit reference
        scale — its own std, floored at 0.1 for zero/small arrays. So
        each array's delta is ~self.scale (default 0.1, i.e. 10%) of
        that array's scale, not ~100% as before. The mutator learns the
        DIRECTION/pattern of the delta; the magnitude is set by the
        explicit per-array reference scale. target_weights is a dict
        {key: array} matching self.target_shapes."""
        delta = self.forward(latent, summary)
        out = {}
        for key, arr in target_weights.items():
            arr = np.asarray(arr, dtype=float)
            d = np.asarray(delta[key], dtype=float)
            ref = max(0.1, float(np.std(arr)))
            target_std = self.scale * ref
            cur_std = float(np.std(d))
            if cur_std > 0:
                d = d * (target_std / cur_std)
            out[key] = arr + d
        return out

    def summary_of(self, target_weights):
        """The per-array std summary, in self.target_shapes order
        (must match the order the input layer was built for)."""
        return np.array([float(np.std(np.asarray(target_weights[key],
                                                 dtype=float)))
                         for key, _ in self.target_shapes], dtype=float)

    # ---------------------------------------------------------------- weights
    def get_weights(self):
        return {"W1": self.W1.copy(), "b1": self.b1.copy(),
                "W2": self.W2.copy(), "b2": self.b2.copy()}

    def set_weights(self, w):
        self.W1 = np.array(w["W1"], dtype=float, copy=True)
        self.b1 = np.array(w["b1"], dtype=float, copy=True)
        self.W2 = np.array(w["W2"], dtype=float, copy=True)
        self.b2 = np.array(w["b2"], dtype=float, copy=True)

    def n_weights(self):
        return int(sum(v.size for v in self.get_weights().values()))

    def save(self, path):
        np.savez(path, **self.get_weights(),
                 scale=np.array([self.scale]))

    def load(self, path):
        d = np.load(path)
        self.set_weights({k: d[k] for k in ("W1", "b1", "W2", "b2")})
        if "scale" in d:
            self.scale = float(d["scale"][0])
