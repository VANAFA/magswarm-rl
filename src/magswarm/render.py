"""Game-style pygame renderer: field map, field lines, N/S coloured sources, particles with their induced
moments and chain links, goal and a HUD.

Pattern (offscreen ``Surface`` -> window in ``human`` mode / numpy array in ``rgb_array`` mode) follows
Farama's MPE2 ``simple_env.py`` and Gymnasium's ``lunar_lander.py`` (both MIT).

Field representation (inspired by the figures of Yang et al., *Device* 2024): the table is tinted by
``|B|`` with the hue given by the vertical component (red = north up, blue = south up, white = in-plane),
and in-plane field lines are traced from seeds around each source. Both layers can be toggled.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

from magswarm.physics import (
    PhysicsParams,
    SimState,
    dipole_field,
    field_on_grid,
    particle_moments,
)
from magswarm.tasks import GoalGeometry

# Palette ----------------------------------------------------------------------------------------
NORTH = (255, 96, 64)  # u > 0 / moment pointing up
SOUTH = (72, 144, 255)  # u < 0 / moment pointing down
OFF = (120, 125, 140)

THEMES = {
    # game look: dark table tinted by the field
    "dark": dict(BG=(16, 18, 24), TABLE=(28, 32, 42), GRID=(44, 50, 64), WALL=(90, 100, 125),
                 PARTICLE=(205, 210, 220), PARTICLE_DARK=(95, 100, 115), PARTICLE_BIG=(240, 200, 110),
                 MOMENT=(255, 236, 150), CHAIN=(255, 255, 255), GOAL=(90, 230, 140), GOAL_DIM=(40, 110, 70),
                 TEXT=(225, 228, 235), TEXT_DIM=(140, 146, 160), FIELD_LINE=(190, 200, 230),
                 PANEL=(22, 25, 33), HIGHLIGHT=(255, 255, 255)),
    # look of the footage in Yang et al. 2024: light stage, dark robots, red annotations
    "paper": dict(BG=(232, 232, 228), TABLE=(248, 248, 245), GRID=(228, 228, 224), WALL=(120, 120, 120),
                  PARTICLE=(40, 40, 44), PARTICLE_DARK=(10, 10, 12), PARTICLE_BIG=(80, 66, 52),
                  MOMENT=(215, 30, 30), CHAIN=(215, 30, 30), GOAL=(215, 30, 30), GOAL_DIM=(240, 160, 160),
                  TEXT=(30, 30, 30), TEXT_DIM=(105, 105, 105), FIELD_LINE=(150, 150, 165),
                  PANEL=(240, 240, 237), HIGHLIGHT=(120, 120, 126)),
}


def _lerp(c0, c1, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c0, c1))


def _polarity_color(u: float):
    if abs(u) < 1e-3:
        return OFF
    base = NORTH if u > 0 else SOUTH
    return _lerp(OFF, base, min(1.0, abs(u)))


class Renderer:
    """Draws a :class:`SimState`. One instance per environment."""

    def __init__(
        self,
        params: PhysicsParams,
        mode: str = "rgb_array",
        table_px: int = 640,
        panel_px: int = 260,
        margin: int = 24,
        field_resolution: int = 96,
        show_field: Optional[bool] = None,
        show_field_lines: bool = True,
        show_arrows: bool = False,
        show_moments: bool = True,
        show_chains: bool = True,
        show_hud: bool = True,
        show_goal: bool = True,
        fps: int = 20,
        title: str = "MagSwarm-RL",
        style: str = "dark",
    ):
        import pygame  # local import: keep the physics importable without a display

        self.pg = pygame
        self.style = style
        self.c = THEMES[style]
        self.mode = mode
        self.table_px = table_px
        self.panel_px = panel_px
        self.margin = margin
        self.field_resolution = field_resolution
        self.show_field = (style == "dark") if show_field is None else show_field  # the paper look has no map
        self.show_field_lines = show_field_lines
        self.show_arrows = show_arrows
        self.show_moments = show_moments
        self.show_chains = show_chains
        self.show_hud = show_hud
        self.show_goal = show_goal
        self.fps = fps
        self.width = margin * 2 + table_px + (panel_px if show_hud else 0)
        self.height = margin * 2 + table_px
        self.ppu = table_px / params.table_size  # pixels per unit length (h)
        self.frame = 0
        self.trails: list = []

        pygame.init()
        pygame.font.init()
        self.font = pygame.font.Font(None, 22)
        self.font_small = pygame.font.Font(None, 18)
        self.font_big = pygame.font.Font(None, 30)
        self.surface = pygame.Surface((self.width, self.height))
        self.screen = None
        self.clock = None
        if mode == "human":
            self.screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption(title)
            self.clock = pygame.time.Clock()

    # ---------------------------------------------------------------------------------------------
    # coordinate helpers
    # ---------------------------------------------------------------------------------------------

    def to_px(self, xy, L: float) -> Tuple[int, int]:
        x, y = float(xy[0]), float(xy[1])
        return int(round(self.margin + x * self.ppu)), int(round(self.margin + (L - y) * self.ppu))

    def to_px_f(self, xy, L: float) -> Tuple[float, float]:
        return self.margin + float(xy[0]) * self.ppu, self.margin + (L - float(xy[1])) * self.ppu

    # ---------------------------------------------------------------------------------------------
    # main entry
    # ---------------------------------------------------------------------------------------------

    def draw(
        self,
        state: SimState,
        goal: Optional[GoalGeometry],
        params: PhysicsParams,
        info: Optional[Dict[str, Any]] = None,
        action: Optional[np.ndarray] = None,
    ):
        pg = self.pg
        L = params.table_size
        self.ppu = self.table_px / L
        s = self.surface
        s.fill(self.c["BG"])
        table_rect = pg.Rect(self.margin, self.margin, self.table_px, self.table_px)
        pg.draw.rect(s, self.c["TABLE"], table_rect)

        if self.show_field:
            self._draw_field_map(state, params, table_rect)
        self._draw_grid(L)
        if self.show_field_lines:
            self._draw_field_lines(state, params)
        if self.show_arrows:
            self._draw_arrows(state, params)
        if goal is not None and self.show_goal:
            self._draw_goal(goal, L)
        self._draw_sources(state, params)
        self._draw_particles(state, params)
        pg.draw.rect(s, self.c["WALL"], table_rect, width=3, border_radius=4)
        if self.show_hud:
            self._draw_hud(state, params, info or {}, action)
        self.frame += 1

        if self.mode == "human":
            self.screen.blit(s, (0, 0))
            pg.event.pump()
            pg.display.flip()
            self.clock.tick(self.fps)
            return None
        return np.transpose(np.array(pg.surfarray.pixels3d(s)), axes=(1, 0, 2)).copy()

    def set_style(self, style: str):
        self.style = style
        self.c = THEMES[style]
        self.show_field = style == "dark"

    def close(self):
        if self.screen is not None:
            self.pg.display.quit()
        self.pg.quit()

    # ---------------------------------------------------------------------------------------------
    # layers
    # ---------------------------------------------------------------------------------------------

    def _draw_grid(self, L: float):
        pg, s = self.pg, self.surface
        step = 1.0  # one source depth
        n = int(L / step)
        for i in range(1, n):
            x0, y0 = self.to_px((i * step, i * step), L)
            pg.draw.line(s, self.c["GRID"], (x0, self.margin), (x0, self.margin + self.table_px), 1)
            pg.draw.line(s, self.c["GRID"], (self.margin, y0), (self.margin + self.table_px, y0), 1)

    def _draw_field_map(self, state: SimState, params: PhysicsParams, rect):
        """Tint the table by |B|; hue from B_z (red: north/up, blue: south/up, white: in-plane)."""
        pg = self.pg
        R = self.field_resolution
        _, b = field_on_grid(state, params, R)  # (R, R, 3), row = y increasing
        norm = np.linalg.norm(b, axis=-1)
        v = np.sqrt(np.clip(norm / 1.2, 0.0, 1.0))  # brightness, saturates near the sources
        bz_frac = np.clip(b[..., 2] / np.maximum(norm, 1e-9), -1.0, 1.0)
        up = np.clip(bz_frac, 0, 1)[..., None]
        down = np.clip(-bz_frac, 0, 1)[..., None]
        flat = (1.0 - np.abs(bz_frac))[..., None]
        tint = up * np.array(NORTH) + down * np.array(SOUTH) + flat * np.array((215, 205, 240))
        rgb = np.array(self.c["TABLE"])[None, None, :] * (1 - v[..., None]) + tint * v[..., None]
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        rgb = rgb[::-1]  # y up -> screen down
        surf = pg.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        surf = pg.transform.smoothscale(surf, (rect.width, rect.height))
        self.surface.blit(surf, rect.topleft)

    def _trace_field_lines(self, state: SimState, params: PhysicsParams, seeds_per_source: int = 14,
                           step: float = 0.08, max_steps: int = 100):
        """Integrate the in-plane field direction forward and backward from seeds around each source."""
        L = params.table_size
        seeds, signs = [], []
        for k in range(state.source_pos.shape[0]):
            if abs(state.source_u[k]) < 0.02:
                continue
            ang = np.linspace(0, 2 * np.pi, seeds_per_source, endpoint=False) + 0.1 * k
            r0 = 0.28
            seeds.append(state.source_pos[k] + r0 * np.stack([np.cos(ang), np.sin(ang)], -1))
            signs.append(np.ones(seeds_per_source))
        if not seeds:
            return []
        seeds = np.concatenate(seeds)
        signs = np.concatenate(signs)
        lines = []
        for direction in (+1.0, -1.0):
            p = seeds.copy()
            alive = np.ones(len(p), dtype=bool)
            path = [p.copy()]
            for _ in range(max_steps):
                b = dipole_field(p, state.source_pos, state.source_m)[:, :2]
                nb = np.linalg.norm(b, axis=-1)
                alive &= nb > 1e-4
                d = b / np.maximum(nb, 1e-12)[:, None]
                # midpoint step along (+1) or against (-1) the field
                mid = p + 0.5 * step * direction * d
                bm = dipole_field(mid, state.source_pos, state.source_m)[:, :2]
                bm = bm / np.maximum(np.linalg.norm(bm, axis=-1), 1e-12)[:, None]
                p = np.where(alive[:, None], p + step * direction * bm, p)
                alive &= (p[:, 0] > 0) & (p[:, 0] < L) & (p[:, 1] > 0) & (p[:, 1] < L)
                # stop when a line falls back into a source
                for k in range(state.source_pos.shape[0]):
                    if abs(state.source_u[k]) > 0.02:
                        alive &= np.linalg.norm(p - state.source_pos[k], axis=-1) > 0.22
                path.append(p.copy())
                if not alive.any():
                    break
            path = np.stack(path, axis=1)  # (n_lines, T, 2)
            for i in range(len(seeds)):
                pts = path[i]
                # trim the stalled tail (repeated points after the line died)
                diffs = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
                keep = int(np.argmax(diffs < 1e-9)) + 1 if np.any(diffs < 1e-9) else len(pts)
                lines.append((pts[:keep], direction * signs[i]))
        return lines

    def _draw_field_lines(self, state: SimState, params: PhysicsParams):
        pg, s, L = self.pg, self.surface, params.table_size
        overlay = pg.Surface((self.width, self.height), pg.SRCALPHA)
        for pts, sign in self._trace_field_lines(state, params):
            if len(pts) < 3:
                continue
            px = [self.to_px_f(p, L) for p in pts]
            pg.draw.aalines(overlay, (*self.c["FIELD_LINE"], 110), False, px)
            # arrow heads along the line, pointing in the direction of B (from N towards S)
            for j in range(12, len(px) - 1, 28):
                self._arrow_head(overlay, px[j], px[j + 1] if sign > 0 else px[j - 1], (*self.c["FIELD_LINE"], 160), 5)
        s.blit(overlay, (0, 0))

    def _arrow_head(self, surf, tail, head, color, size):
        dx, dy = head[0] - tail[0], head[1] - tail[1]
        n = math.hypot(dx, dy)
        if n < 1e-6:
            return
        ux, uy = dx / n, dy / n
        tip = (tail[0] + ux * size, tail[1] + uy * size)
        left = (tail[0] - uy * size * 0.6, tail[1] + ux * size * 0.6)
        right = (tail[0] + uy * size * 0.6, tail[1] - ux * size * 0.6)
        self.pg.draw.polygon(surf, color, [tip, left, right])

    def _draw_arrows(self, state: SimState, params: PhysicsParams, n: int = 20):
        """Coarse quiver of the in-plane field."""
        pg, s, L = self.pg, self.surface, params.table_size
        overlay = pg.Surface((self.width, self.height), pg.SRCALPHA)
        xy, b = field_on_grid(state, params, n)
        bxy = b[..., :2].reshape(-1, 2)
        pts = xy.reshape(-1, 2)
        mag = np.linalg.norm(bxy, axis=-1)
        scale = 0.5 * L / n
        for p, v, m in zip(pts, bxy, mag):
            if m < 1e-3:
                continue
            d = v / m * scale * min(1.0, 0.3 + m)
            a, c = self.to_px_f(p - 0.5 * d, L), self.to_px_f(p + 0.5 * d, L)
            pg.draw.line(overlay, (*self.c["FIELD_LINE"], 150), a, c, 1)
            self._arrow_head(overlay, c, (2 * c[0] - a[0], 2 * c[1] - a[1]), (*self.c["FIELD_LINE"], 150), 4)
        s.blit(overlay, (0, 0))

    def _draw_goal(self, goal: GoalGeometry, L: float):
        pg, s = self.pg, self.surface
        c = self.to_px(goal.center, L)
        r = max(4, int(goal.radius * self.ppu))
        if goal.kind == "point":
            pg.draw.circle(s, self.c["GOAL_DIM"], c, r, 1)
            pg.draw.circle(s, self.c["GOAL"], c, 4)
            pg.draw.line(s, self.c["GOAL"], (c[0] - r - 6, c[1]), (c[0] - r + 2, c[1]), 2)
            pg.draw.line(s, self.c["GOAL"], (c[0] + r - 2, c[1]), (c[0] + r + 6, c[1]), 2)
            pg.draw.line(s, self.c["GOAL"], (c[0], c[1] - r - 6), (c[0], c[1] - r + 2), 2)
            pg.draw.line(s, self.c["GOAL"], (c[0], c[1] + r - 2), (c[0], c[1] + r + 6), 2)
        else:
            overlay = pg.Surface((self.width, self.height), pg.SRCALPHA)
            pg.draw.circle(overlay, (*self.c["GOAL"], 28), c, r)
            s.blit(overlay, (0, 0))
            self._dashed_circle(s, self.c["GOAL"], c, r, 2)

    def _dashed_circle(self, surf, color, center, radius, width, dashes=36):
        pg = self.pg
        for i in range(dashes):
            if i % 2:
                continue
            a0 = 2 * math.pi * i / dashes
            a1 = 2 * math.pi * (i + 1) / dashes
            pts = [
                (center[0] + radius * math.cos(a), center[1] - radius * math.sin(a))
                for a in np.linspace(a0, a1, 4)
            ]
            pg.draw.lines(surf, color, False, pts, width)

    def _poly(self, centre, along, across, half_len, half_wid, L):
        """Screen polygon of a rectangle in table coordinates."""
        pts = [centre + sa * half_len * along + sb * half_wid * across for sa, sb in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        return [self.to_px_f(p, L) for p in pts]

    def _draw_sources(self, state: SimState, params: PhysicsParams):
        """Each magnet is a fixed rotor seen from above: its moment as a bar magnet (N red, S blue), the
        vertical part as a disc, the shaft's horizontal part as a dashed axis and its vertical spin as an arc."""
        pg, s, L = self.pg, self.surface, params.table_size
        overlay = pg.Surface((self.width, self.height), pg.SRCALPHA)
        R = 0.34
        for k in range(state.source_pos.shape[0]):
            u, d, w = float(state.source_u[k]), state.source_dir[k], state.source_omega[k]
            p = state.source_pos[k]
            c = self.to_px(p, L)
            alpha = int(70 + 185 * u)
            pg.draw.circle(overlay, (*self.c["PANEL"], 150), c, int(R * self.ppu))
            pg.draw.circle(overlay, (*self.c["WALL"], 220), c, int(R * self.ppu), 2)
            for ang in np.arange(4) * np.pi / 2:  # mount marks: the magnet is bolted in place
                e = p + R * np.array([np.cos(ang), np.sin(ang)])
                pg.draw.line(overlay, (*self.c["WALL"], 220), self.to_px_f(p + 0.8 * (e - p), L), self.to_px_f(e, L), 2)
            dxy = d[:2]
            hl = 0.8 * R * np.linalg.norm(dxy)
            if hl > 0.02:
                along = dxy / np.linalg.norm(dxy)
                across = np.array([-along[1], along[0]])
                pg.draw.polygon(overlay, (*NORTH, alpha), self._poly(p + 0.5 * hl * along, along, across, 0.5 * hl, 0.11, L))
                pg.draw.polygon(overlay, (*SOUTH, alpha), self._poly(p - 0.5 * hl * along, along, across, 0.5 * hl, 0.11, L))
            if abs(d[2]) > 0.05:
                pg.draw.circle(overlay, (*(NORTH if d[2] > 0 else SOUTH), alpha), c, int(0.16 * self.ppu * abs(d[2])) + 2)
                if abs(d[2]) > 0.6:
                    txt = self.font.render("N" if d[2] > 0 else "S", True, (255, 255, 255))
                    overlay.blit(txt, txt.get_rect(center=c))
            rate = np.linalg.norm(w) / params.omega_max
            if rate > 0.02:
                spin_col = (*self.c["TEXT"], 230)
                wxy = w[:2] / params.omega_max
                if np.linalg.norm(wxy) > 0.05:  # shaft's horizontal part (right-hand rule)
                    a = wxy / np.linalg.norm(wxy) * (R + 0.12 + 0.3 * np.linalg.norm(wxy))
                    p0, p1 = self.to_px_f(p - a, L), self.to_px_f(p + a, L)
                    for t in np.linspace(0, 1, 9)[:-1:2]:
                        q0 = (p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t)
                        q1 = (p0[0] + (p1[0] - p0[0]) * (t + 0.125), p0[1] + (p1[1] - p0[1]) * (t + 0.125))
                        pg.draw.line(overlay, spin_col, q0, q1, 2)
                    self._arrow_head(overlay, p1, (2 * p1[0] - p0[0], 2 * p1[1] - p0[1]), spin_col, 7)
                if abs(w[2]) / params.omega_max > 0.05:  # vertical spin: arc around the rim
                    span = np.sign(w[2]) * (0.4 + 4.5 * abs(w[2]) / params.omega_max)
                    angs = np.linspace(0.3, 0.3 + span, 24)
                    arc = [self.to_px_f(p + (R + 0.07) * np.array([np.cos(t), np.sin(t)]), L) for t in angs]
                    pg.draw.lines(overlay, spin_col, False, arc, 2)
                    self._arrow_head(overlay, arc[-1], (2 * arc[-1][0] - arc[-2][0], 2 * arc[-1][1] - arc[-2][1]), spin_col, 7)
            tag = self.font_small.render(f"{k + 1}", True, self.c["TEXT_DIM"])
            overlay.blit(tag, (c[0] + int(R * self.ppu) + 3, c[1] - int(R * self.ppu) - 6))
        s.blit(overlay, (0, 0))

    def _draw_particles(self, state: SimState, params: PhysicsParams):
        pg, s, L = self.pg, self.surface, params.table_size
        pos = state.particle_pos
        n = pos.shape[0]
        if n == 0:
            return
        radii = params.particle_radius * state.particle_size
        b = dipole_field(pos, state.source_pos, state.source_m)
        m = particle_moments(state, params, b)
        if self.show_chains and n > 1:
            d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
            touch = d < (radii[:, None] + radii[None, :]) * 1.08
            for i, j in zip(*np.triu_indices(n, 1)):
                if touch[i, j]:
                    pg.draw.line(s, self.c["CHAIN"], self.to_px(pos[i], L), self.to_px(pos[j], L), 2)
        robot = params.particle_kind == "permanent"
        for i in range(n):
            c = self.to_px(pos[i], L)
            a = radii[i]
            col = self.c["PARTICLE_BIG"] if state.particle_size[i] > 1.2 else self.c["PARTICLE"]
            if robot:
                # cuboid robot (2:1, as in the paper) seen from above: a standing robot shows a square
                long_ax = state.particle_rot[i, :, 0]
                flat = np.linalg.norm(long_ax[:2])
                ref = long_ax[:2] if flat > 0.05 else state.particle_rot[i, :2, 1]
                along = ref / max(np.linalg.norm(ref), 1e-9)
                across = np.array([-along[1], along[0]])
                half_len = 0.65 * a + 0.65 * a * flat
                poly = self._poly(pos[i], along, across, half_len, 0.65 * a, L)
                pg.draw.polygon(s, col, poly)
                pg.draw.polygon(s, self.c["PARTICLE_DARK"], poly, 1)
            else:
                r = max(3, int(a * self.ppu))
                pg.draw.circle(s, self.c["PARTICLE_DARK"], c, r + 1)
                pg.draw.circle(s, col, c, r)
                pg.draw.circle(s, self.c["HIGHLIGHT"], (c[0] - r // 3, c[1] - r // 3), max(1, r // 3))
            total = np.linalg.norm(m[i])
            if self.show_moments and total > 0.03:
                mxy = m[i, :2]
                # fade with |m| so weakly magnetised soft particles show (almost) no arrow
                length = np.linalg.norm(mxy) / total * 2.2 * a * self.ppu * min(1.0, total / 0.3)
                if length > 1.5:
                    d = mxy / np.linalg.norm(mxy)
                    tail = (c[0] - d[0] * length * 0.6, c[1] + d[1] * length * 0.6)
                    head = (c[0] + d[0] * length, c[1] - d[1] * length)
                    pg.draw.line(s, self.c["MOMENT"], tail, head, 2)
                    self._arrow_head(s, head, (2 * head[0] - tail[0], 2 * head[1] - tail[1]), self.c["MOMENT"], 5)
                if abs(m[i, 2]) / total > 0.3:
                    pg.draw.circle(s, NORTH if m[i, 2] > 0 else SOUTH, c, max(2, int(0.4 * a * self.ppu)))

    def _draw_hud(self, state: SimState, params: PhysicsParams, info: Dict[str, Any], action):
        pg, s = self.pg, self.surface
        x0 = self.margin * 2 + self.table_px
        y = self.margin
        pg.draw.rect(s, self.c["PANEL"], pg.Rect(x0 - 8, 0, self.panel_px + 8, self.height))

        def line(text, color=self.c["TEXT"], font=None, dy=22):
            nonlocal y
            surf = (font or self.font).render(text, True, color)
            s.blit(surf, (x0, y))
            y += dy

        line("MagSwarm-RL", self.c["TEXT"], self.font_big, 30)
        line(f"step {info.get('step', 0)}   t = {state.time:.2f}", self.c["TEXT_DIM"])
        succ = info.get("is_success", False)
        if self.show_goal:
            line("SUCCESS" if succ else "running", self.c["GOAL"] if succ else self.c["TEXT_DIM"])
        y += 6
        for k in range(state.source_pos.shape[0]):
            d = state.source_dir[k]
            col = _polarity_color(float(d[2]))
            line(f"magnet {k + 1}  m = ({d[0]:+.2f}, {d[1]:+.2f}, {d[2]:+.2f})", col, self.font_small, 16)
            for name, val in (("u", state.source_u[k]), ("spin", np.linalg.norm(state.source_omega[k]) / params.omega_max)):
                s.blit(self.font_small.render(name, True, self.c["TEXT_DIM"]), (x0, y - 2))
                self._bar(x0 + 40, y, self.panel_px - 76, 8, float(val), col, signed=False)
                y += 14
            y += 4
        y += 6
        line(f"particles: {state.n_particles}   sizes: " +
             ", ".join(f"{v:g}" for v in np.unique(state.particle_size)), self.c["TEXT_DIM"])
        skip = {"step", "is_success", "action_penalty"}
        if not self.show_goal:  # goal metrics mean nothing without the goal on screen
            skip |= set(info) - {"energy"}
        for k, v in info.items():
            if k in skip:
                continue
            if isinstance(v, (float, np.floating)):
                line(f"{k}: {v:.3f}", self.c["TEXT_DIM"])
            elif isinstance(v, (int, bool, np.integer)):
                line(f"{k}: {v}", self.c["TEXT_DIM"])
        if action is not None:
            y += 6
            line("action", self.c["TEXT_DIM"])
            a = np.asarray(action).ravel()
            names = ["wx", "wy", "wz", "u"]
            for k in range(len(a) // 4):
                for j in range(4):
                    lbl = self.font_small.render(f"{k + 1}.{names[j]}", True, self.c["TEXT_DIM"])
                    s.blit(lbl, (x0, y - 2))
                    self._bar(x0 + 44, y, self.panel_px - 80, 8, float(a[4 * k + j]), self.c["WALL"])
                    y += 13
        hint_y = self.height - self.margin - 8 * 16
        if y > hint_y:  # short window: no room for the key hints
            return
        y = hint_y
        for t in ["map: red = field up, blue = down,", "white = in-plane. Lines: in-plane B.",
                  "robots: arrow = magnetization M,", "dot = vertical part, link = chain",
                  "magnet: bar = moment, dashed = spin axis",
                  "F map  G lines  V arrows  M moments", "O goal  P look  H hud  Tab control",
                  "R reload yaml  N new layout  Esc quit"]:
            line(t, self.c["TEXT_DIM"], self.font_small, 16)

    def _bar(self, x, y, w, h, value, color, signed=True):
        pg, s = self.pg, self.surface
        pg.draw.rect(s, self.c["GRID"], pg.Rect(x, y, w, h), border_radius=3)
        if not signed:
            pg.draw.rect(s, color, pg.Rect(x, y, int(max(0.0, min(1.0, float(value))) * w), h), border_radius=3)
            return
        mid = x + w // 2
        v = max(-1.0, min(1.0, float(value)))
        if v >= 0:
            pg.draw.rect(s, color, pg.Rect(mid, y, int(v * w / 2), h), border_radius=3)
        else:
            pg.draw.rect(s, color, pg.Rect(mid + int(v * w / 2), y, int(-v * w / 2), h), border_radius=3)
        pg.draw.line(s, self.c["TEXT_DIM"], (mid, y), (mid, y + h), 1)
