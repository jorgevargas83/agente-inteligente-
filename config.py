import numpy as np

SEED = 10
rng = np.random.default_rng(SEED)

W, H = 1280, 800
FPS = 60

# Evolución
POP_SIZE = 10
GENERATIONS = 150
ELITE_FRAC = 0.20
MUT_RATE = 0.12
MUT_SCALE = 0.30

# Simulación
MAX_STEPS = 1100
MAX_STEER = 0.28
SPEED = 5

# Pista
TRACK_HALF_WIDTH = 30

# Anti-contravía
WRONG_WAY_DS_THRESHOLD = -0.8
WRONG_WAY_FRAMES_LIMIT = 8

# (Ya no hay panel)
PANEL_W = 0

# Visual
BG = (12, 12, 16)
WHITE = (235, 235, 235)
GRAY = (130, 130, 130)
GOLD = (255, 215, 70)
RED = (220, 60, 60)
BOT = (60, 200, 140)