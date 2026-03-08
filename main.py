import pygame
import numpy as np
import sys

from config import *
from tracks_data import TRACK_ORDER
from tracks import make_track
from neural import TinyNN
from genetics import crossover, mutate
from car import Car
from draw import draw_track, draw_car

def handle_events(paused_ref):
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit(0)
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                pygame.quit()
                sys.exit(0)
            if event.key == pygame.K_SPACE:
                paused_ref[0] = not paused_ref[0]

def get_next_valid_track(track_idx):
    # busca la siguiente pista que no sea "quebrada"
    for _ in range(len(TRACK_ORDER)):
        track_idx = (track_idx + 1) % len(TRACK_ORDER)
        name = TRACK_ORDER[track_idx]
        track = make_track(name)
        if track is not None:
            return track_idx, name, track
    # si todas fallan (raro), cae en la primera sin validar
    name = TRACK_ORDER[0]
    return 0, name, make_track(name)

def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Neuroevolución: bots aprendiendo pistas")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 18)

    track_idx = 0
    track_name = TRACK_ORDER[track_idx]
    track = make_track(track_name)
    if track is None:
        track_idx, track_name, track = get_next_valid_track(track_idx)

    genome_size = TinyNN().size
    population = rng.normal(0, 0.7, size=(POP_SIZE, genome_size))
    elite_n = max(2, int(POP_SIZE * ELITE_FRAC))

    paused = [False]
    gen = 1

    while gen <= GENERATIONS:
        cars = [Car(population[i].copy(), track) for i in range(POP_SIZE)]

        # carrera
        for step in range(MAX_STEPS):
            handle_events(paused)

            if not paused[0]:
                alive_now = 0
                for car in cars:
                    if car.alive:
                        car.step()
                    if car.alive:
                        alive_now += 1
                if alive_now == 0:
                    break

            leader_idx = int(np.argmax([c.fitness for c in cars]))

            screen.fill(BG)
            draw_track(screen, track)

            for i, car in enumerate(cars):
                draw_car(screen, car, is_leader=(i == leader_idx and car.alive))

            alive_now = sum(1 for c in cars if c.alive)
            best_fit = float(np.max([c.fitness for c in cars]))
            avg_fit = float(np.mean([c.fitness for c in cars]))

            hud1 = font.render(
                f"Pista: {track_name} | Gen {gen}/{GENERATIONS} | vivos {alive_now}/{POP_SIZE} | best {best_fit:.1f} avg {avg_fit:.1f}",
                True, WHITE
            )
            hud2 = font.render(
                f"ancho={TRACK_HALF_WIDTH:.0f} vel={SPEED:.1f} mut={MUT_RATE:.2f}/{MUT_SCALE:.2f} | ESPACIO pausa | ESC salir",
                True, (190,190,190)
            )
            screen.blit(hud1, (12, 10))
            screen.blit(hud2, (12, 34))

            if paused[0]:
                hudp = font.render("PAUSA (ESPACIO para continuar)", True, (255, 230, 120))
                screen.blit(hudp, (12, 58))

            pygame.display.flip()
            clock.tick(FPS)

        # fitness final + bonus
        fitness = np.array([c.fitness + (250.0 if c.alive else -80.0) for c in cars])

        # selección
        order = np.argsort(fitness)[::-1]
        population = population[order]

        new_population = []

        # élite
        for k in range(elite_n):
            new_population.append(population[k].copy())

        # hijos
        while len(new_population) < POP_SIZE:
            p1_idx = rng.integers(0, elite_n)
            p2_idx = rng.integers(0, elite_n)
            g1 = new_population[p1_idx]
            g2 = new_population[p2_idx]
            child = crossover(g1, g2)
            child = mutate(child)
            new_population.append(child)

        population = np.vstack(new_population)

        # ✅ al terminar la carrera: cambiar a la siguiente pista (saltando quebradas)
        track_idx, track_name, track = get_next_valid_track(track_idx)

        gen += 1

if __name__ == "__main__":
    main()