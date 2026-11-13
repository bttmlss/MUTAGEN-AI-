#!/usr/bin/env python3
"""GaussianDeltaMutator: a trainable low-rank Gaussian policy that creates
the mutation. Gemini Solution 1 (2026-11-09), built by Muse.

The problem it solves: the EditPolicy's REINFORCE training is built for
DISCRETE actions (109 edits), but the delta we need is CONTINUOUS
(9,608 numbers — the patient's weights). This mutator turns the
continuous problem into a small continuous-action problem.

How it works:
- A latent vector z in R^K (K=8 by default). The mutator outputs a
  Gaussian distribution over z: mu = f(x), log sigma = g(x), and
  z = mu + sigma * epsilon.
- A FIXED, seeded decoder D (9608 x K) turns z into the delta:
  delta = D z, applied as W_patient = W_base + SCALE * delta
  (SCALE = 0.1). The decoder has K directions through the patient's
  weight space. The mutator learns which directions to favor and how
  strongly to combine them — it does NOT learn 9,608 independent
  numbers.
- Per-block decoder normalization (the scale correction, Gemini's
  catch): for block b with reference scale s_b, D entries ~
  N(0, s_b^2 / K). With z ~ N(0, I), the delta for block b has std
  s_b, so the applied delta (x SCALE=0.1) is ~10% of that block's
  scale. s_b is the array's explicit reference scale (its own std,
  floored at 0.1 for zero/small arrays).
- Training: continuous REINFORCE on the arena fitness. The gradient
  is the Gaussian log-prob gradient (no differentiation through the
  patient or its evaluation):
      d/dmu log p(z) = (z - mu) / sigma^2
      d/dlogstd log p(z) = (z - mu)^2 / sigma^2 - 1
  Advantages are leave-one-out normalized (same formula as
  EditPolicy.advantages: baseline = mean of the other samples in the
  group, divided by a running std, clipped to +-3). A KL penalty
  against a standard normal prior keeps the distribution from
  drifting too far: KL = 0.5 * sum(mu^2 + sigma^2 - log sigma^2 - 1).
- Sample efficiency (Gemini's call): the encoder and the head weights
  are FROZEN initially; only the output biases (bmu, blogstd) are
  trained. That is 2K = 16 trainable parameters for K=8, instead of
  thousands. Unfreeze more only after enough evaluations accumulate.
- The patient is never touched by this file except through the delta
  it returns. The patient stays fixed; only this mutator learns.
"""
import math

import numpy as np


class GaussianDeltaMutator:
    """A low-rank Gaussian policy over a latent vector, decoded into a
    full patient weight delta."""

    def __init__(self, target_shapes, latent_dim=8, hidden=48,
                 context_dim=81, seed=0, scale=0.1, lr=5e-3,
                 kl_coef=0.02, wd=1e-4, clip=1.0):
        """target_shapes: list of (key, shape) for the patient, in a
        fixed order. latent_dim K: size of z. hidden: hidden units
        (48, like EditPolicy). context_dim: size of the context vector
        (81, like STATE_DIM). scale: the magnitude multiplier applied
        to the decoded delta (0.1 = 10% of each block's scale)."""
        self.target_shapes = list(target_shapes)
        self.target_sizes = [int(np.prod(s)) for _, s in self.target_shapes]
        self.target_total = int(sum(self.target_sizes))
        self.latent_dim = int(latent_dim)
        self.hidden = int(hidden)
        self.context_dim = int(context_dim)
        self.scale = float(scale)
        self.lr = float(lr)
        self.kl_coef = float(kl_coef)
        self.wd = float(wd)
        self.clip = float(clip)
        rng = np.random.default_rng(seed)
        # Encoder (frozen initially): context -> hidden.
        self.W_in = rng.normal(0.0, 0.1, size=(self.context_dim, self.hidden))
        self.b_in = np.zeros(self.hidden)
        # Output heads (weights frozen initially; only the biases train).
        self.Wmu = rng.normal(0.0, 0.1, size=(self.hidden, self.latent_dim))
        self.bmu = np.zeros(self.latent_dim)
        self.Wlogstd = rng.normal(0.0, 0.1, size=(self.hidden, self.latent_dim))
        # Start near sigma=1 (logstd=0) so the first samples are ~N(mu, I).
        self.blogstd = np.zeros(self.latent_dim)
        # Fixed, seeded decoder D (target_total x K). Built lazily once
        # the per-block reference scales are known (see build_decoder).
        self.decoder = None
        self.ref_scales = None
        self._decoder_seed = seed
        # Adam state for the trainable params (bmu, blogstd only).
        self.m = {"bmu": np.zeros(self.latent_dim),
                  "blogstd": np.zeros(self.latent_dim)}
        self.vv = {"bmu": np.zeros(self.latent_dim),
                   "blogstd": np.zeros(self.latent_dim)}
        self.t = 0
        # Running std for advantage normalization (like EditPolicy.sigma).
        self.sigma = None
        self.history = []

    # ------------------------------------------------------------------ decoder
    def build_decoder(self, ref_scales):
        """Build the fixed decoder D from per-block reference scales.
        ref_scales: list of s_b, one per target array, in
        target_shapes order. D entries for block b ~ N(0, s_b^2 / K),
        so with z ~ N(0, I) the delta for block b has std s_b. The
        decoder is fixed after this (seeded, not trained)."""
        ref_scales = [float(s) for s in ref_scales]
        if len(ref_scales) != len(self.target_shapes):
            raise ValueError("ref_scales must have one entry per target array")
        self.ref_scales = ref_scales
        rng = np.random.default_rng(self._decoder_seed + 999)
        D = np.zeros((self.target_total, self.latent_dim))
        i = 0
        for (key, shape), n, s_b in zip(self.target_shapes,
                                        self.target_sizes, ref_scales):
            D[i:i + n, :] = rng.normal(0.0, s_b / math.sqrt(self.latent_dim),
                                       size=(n, self.latent_dim))
            i += n
        self.decoder = D
        return D

    @staticmethod
    def ref_scales_of(target_weights, floor=0.1):
        """Explicit per-array reference scales: the array's own std,
        floored at `floor` for zero/small arrays. Returns a list in
        the order of target_weights' keys — the caller must pass the
        weights in target_shapes order (use an ordered dict or sort by
        target_shapes)."""
        return [max(floor, float(np.std(np.asarray(v, dtype=float))))
                for v in target_weights.values()]

    # ------------------------------------------------------------------ forward
    def forward(self, context):
        """context: (context_dim,) vector. Returns (mu, logstd), each
        (latent_dim,). logstd is clipped to [-3, 1] to keep sigma sane."""
        x = np.asarray(context, dtype=float)
        h = np.tanh(x @ self.W_in + self.b_in)
        mu = h @ self.Wmu + self.bmu
        logstd = h @ self.Wlogstd + self.blogstd
        logstd = np.clip(logstd, -3.0, 1.0)
        return mu, logstd

    def sample(self, context, rng, antithetic=False):
        """Draw z ~ N(mu, sigma^2). Returns (z, mu, logstd). If
        antithetic, also returns the mirrored z' = mu - sigma*eps
        (same mu/logstd)."""
        mu, logstd = self.forward(context)
        sigma = np.exp(logstd)
        eps = rng.normal(0.0, 1.0, size=self.latent_dim)
        z = mu + sigma * eps
        if antithetic:
            z_mirror = mu - sigma * eps
            return (z, mu, logstd), (z_mirror, mu, logstd)
        return (z, mu, logstd), None

    # ------------------------------------------------------------------ decode
    def decode(self, z):
        """z: (latent_dim,). Returns a dict {key: delta} with each
        delta shaped like its target array (the RAW decoded delta,
        NOT yet multiplied by self.scale)."""
        if self.decoder is None:
            raise RuntimeError("build_decoder() must be called first")
        flat = self.decoder @ np.asarray(z, dtype=float)
        out = {}
        i = 0
        for (key, shape), n in zip(self.target_shapes, self.target_sizes):
            out[key] = flat[i:i + n].reshape(shape).copy()
            i += n
        return out

    def apply_delta(self, base_weights, z):
        """Return a new target-weight dict: base + SCALE * decode(z).
        base_weights is a dict {key: array} matching target_shapes."""
        delta = self.decode(z)
        out = {}
        for key, arr in base_weights.items():
            out[key] = np.asarray(arr, dtype=float) + self.scale * delta[key]
        return out

    # ------------------------------------------------------------------ training
    def _gaussian_grads(self, z, mu, logstd, adv):
        """Gradient of (-adv * log p(z)) w.r.t. (mu, logstd), per
        latent dim. Returns (g_mu, g_logstd)."""
        sigma = np.exp(logstd)
        var = sigma ** 2
        # d/dmu log p = (z - mu) / sigma^2 ; d/dlogstd log p = (z-mu)^2/sigma^2 - 1.
        # Loss is -adv * log p, so the gradient is -adv * (that).
        g_mu = -adv * (z - mu) / var
        g_logstd = -adv * ((z - mu) ** 2 / var - 1.0)
        return g_mu, g_logstd

    def _kl_grads(self, mu, logstd):
        """Gradient of KL(N(mu,sigma^2) || N(0,1)) = 0.5*sum(mu^2 +
        sigma^2 - log sigma^2 - 1) w.r.t. (mu, logstd)."""
        sigma = np.exp(logstd)
        g_mu = mu
        g_logstd = sigma ** 2 - 1.0
        return g_mu, g_logstd

    def advantages(self, fitnesses):
        """Leave-one-out advantages for a list of fitness values in
        one group (one generation), normalized by a running std and
        clipped to +-3. Same formula as EditPolicy.advantages."""
        fitnesses = [float(f) for f in fitnesses]
        n = len(fitnesses)
        raw = []
        advs = []
        for i, f in enumerate(fitnesses):
            if n > 1:
                base = (sum(fitnesses) - f) / (n - 1)
            else:
                base = 0.0
            a = f - base
            advs.append(a)
            raw.append(a)
        if raw:
            sd = float(np.std(raw))
            self.sigma = sd if self.sigma is None else 0.9 * self.sigma + 0.1 * sd
        scale = (self.sigma or 0.0) + 0.02
        return [max(-3.0, min(3.0, a / scale)) for a in advs]

    def update_delta(self, samples):
        """One Adam step on (bmu, blogstd) only — the encoder and head
        weights stay frozen. samples: list of (z, mu, logstd,
        advantage). Returns a stats dict. The loss is
        -sum A*log p(z) + kl_coef * KL(N(mu,sigma^2)||N(0,1)), plus
        weight decay on the trainable biases."""
        if not samples:
            return {"loss": 0.0, "n": 0, "grad_norm": 0.0}
        g_bmu = np.zeros(self.latent_dim)
        g_blogstd = np.zeros(self.latent_dim)
        loss = 0.0
        for z, mu, logstd, adv in samples:
            z = np.asarray(z, dtype=float)
            mu = np.asarray(mu, dtype=float)
            logstd = np.asarray(logstd, dtype=float)
            sigma = np.exp(logstd)
            # -adv * log p(z) (up to a constant).
            logp = -0.5 * np.sum(2.0 * logstd + (z - mu) ** 2 / sigma ** 2)
            loss += -adv * logp
            gm, gl = self._gaussian_grads(z, mu, logstd, adv)
            g_bmu += gm
            g_blogstd += gl
        # KL penalty against a standard normal prior (same mu/logstd
        # for all samples in a generation, so add it once per sample
        # set — use the first sample's mu/logstd).
        mu0 = np.asarray(samples[0][1], dtype=float)
        logstd0 = np.asarray(samples[0][2], dtype=float)
        sigma0 = np.exp(logstd0)
        kl = 0.5 * float(np.sum(mu0 ** 2 + sigma0 ** 2 - 2.0 * logstd0 - 1.0))
        loss += self.kl_coef * kl * len(samples)
        km, kl_ = self._kl_grads(mu0, logstd0)
        g_bmu += self.kl_coef * len(samples) * km
        g_blogstd += self.kl_coef * len(samples) * kl_
        # Normalize by the number of samples (like EditPolicy).
        n = len(samples)
        g_bmu /= n
        g_blogstd /= n
        loss /= n
        # Weight decay on the trainable biases.
        g_bmu = g_bmu + self.wd * self.bmu
        g_blogstd = g_blogstd + self.wd * self.blogstd
        grads = {"bmu": g_bmu, "blogstd": g_blogstd}
        gn = math.sqrt(sum(float((x * x).sum()) for x in grads.values()))
        if gn > self.clip:
            for k in grads:
                grads[k] *= self.clip / gn
        self.t += 1
        b1, b2 = 0.9, 0.999
        for k, p in (("bmu", self.bmu), ("blogstd", self.blogstd)):
            self.m[k] = b1 * self.m[k] + (1 - b1) * grads[k]
            self.vv[k] = b2 * self.vv[k] + (1 - b2) * grads[k] ** 2
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.vv[k] / (1 - b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)
        st = {"loss": float(loss), "n": n, "grad_norm": float(gn),
              "mu": [round(float(x), 4) for x in self.bmu],
              "logstd": [round(float(x), 4) for x in self.blogstd]}
        self.history.append(st)
        return st

    # ------------------------------------------------------------------ persistence
    def get_state(self):
        """Everything needed to resume: the network weights, the
        decoder seed + ref scales, and the optimizer state."""
        return {"W_in": self.W_in.copy(), "b_in": self.b_in.copy(),
                "Wmu": self.Wmu.copy(), "bmu": self.bmu.copy(),
                "Wlogstd": self.Wlogstd.copy(), "blogstd": self.blogstd.copy(),
                "decoder_seed": self._decoder_seed,
                "ref_scales": list(self.ref_scales) if self.ref_scales else None,
                "m_bmu": self.m["bmu"].copy(), "v_bmu": self.vv["bmu"].copy(),
                "m_blogstd": self.m["blogstd"].copy(),
                "v_blogstd": self.vv["blogstd"].copy(),
                "t": self.t,
                "sigma": self.sigma if self.sigma is not None else -1.0,
                "scale": self.scale}

    def set_state(self, s):
        self.W_in = np.array(s["W_in"], dtype=float, copy=True)
        self.b_in = np.array(s["b_in"], dtype=float, copy=True)
        self.Wmu = np.array(s["Wmu"], dtype=float, copy=True)
        self.bmu = np.array(s["bmu"], dtype=float, copy=True)
        self.Wlogstd = np.array(s["Wlogstd"], dtype=float, copy=True)
        self.blogstd = np.array(s["blogstd"], dtype=float, copy=True)
        self._decoder_seed = int(s["decoder_seed"])
        if s["ref_scales"] is not None:
            self.build_decoder([float(x) for x in s["ref_scales"]])
        self.m = {"bmu": np.array(s["m_bmu"], dtype=float, copy=True),
                  "blogstd": np.array(s["m_blogstd"], dtype=float, copy=True)}
        self.vv = {"bmu": np.array(s["v_bmu"], dtype=float, copy=True),
                   "blogstd": np.array(s["v_blogstd"], dtype=float, copy=True)}
        self.t = int(s["t"])
        self.sigma = None if float(s["sigma"]) < 0 else float(s["sigma"])
        self.scale = float(s["scale"])

    def save(self, path):
        st = self.get_state()
        # np.savez needs plain arrays; store the ref scales as an array.
        st["ref_scales"] = (np.array(st["ref_scales"], dtype=float)
                            if st["ref_scales"] is not None else np.array([]))
        np.savez(path, **st)

    def load(self, path):
        d = np.load(path)
        s = {k: d[k] for k in d.files}
        # Convert back to the forms set_state expects.
        s["ref_scales"] = (list(s["ref_scales"]) if s["ref_scales"].size
                           else None)
        s["decoder_seed"] = int(s["decoder_seed"])
        s["t"] = int(s["t"])
        s["sigma"] = float(s["sigma"])
        s["scale"] = float(s["scale"])
        self.set_state(s)
