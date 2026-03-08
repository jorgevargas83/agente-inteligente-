import numpy as np
from config import rng, MUT_RATE, MUT_SCALE

def crossover(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    mask = rng.random(a.shape[0]) < 0.5
    return np.where(mask, a, b)

def mutate(g: np.ndarray) -> np.ndarray:
    child = g.copy()
    m = rng.random(child.shape[0]) < MUT_RATE
    child[m] += rng.normal(0, MUT_SCALE, size=np.sum(m))
    return child