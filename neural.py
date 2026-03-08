import numpy as np
from config import rng

class TinyNN:
    def __init__(self, n_in=7, n_h=10, n_out=1, genome=None):
        self.n_in = n_in
        self.n_h = n_h
        self.n_out = n_out
        self.size = (n_in*n_h) + n_h + (n_h*n_out) + n_out
        self.genome = rng.normal(0, 0.7, size=self.size) if genome is None else genome.astype(np.float64, copy=True)

    def forward(self, x: np.ndarray) -> np.ndarray:
        idx = 0
        W1 = self.genome[idx: idx + self.n_in*self.n_h].reshape(self.n_in, self.n_h); idx += self.n_in*self.n_h
        b1 = self.genome[idx: idx + self.n_h]; idx += self.n_h
        W2 = self.genome[idx: idx + self.n_h*self.n_out].reshape(self.n_h, self.n_out); idx += self.n_h*self.n_out
        b2 = self.genome[idx: idx + self.n_out]
        h = np.tanh(x @ W1 + b1)
        out = np.tanh(h @ W2 + b2)
        return out