"""Experimental Technical / Practice output. Imported only on explicit request."""

import math
from time import perf_counter

import cv2
import numpy as np
import pygame

from racing.track import edges

from . import draw, gl_shaders, lighting
from .camera import world_to_screen
from .gl_context import ADD, ALPHA, BGRA, BLEND, MULTIPLY, TEXTURE, Context
from .tyre_marks import opacity

# Partition the fixed layout, including transient overlays in the world viewport.
REGIONS = (
    (0, 0, 1600, 39),
    (1224, 39, 376, 861),
    (0, 668, 1224, 232),
    (0, 39, 1224, 205),
    (0, 244, 690, 260),
    (0, 504, 690, 164),
    (690, 244, 534, 212),
    (690, 456, 534, 212),
)


def strips(marks, cam, width):
    """Emit shared edge vertices for contiguous visible segments in chronological order."""
    radius = math.hypot(cam.W, cam.H) * 0.5 / cam.scale + 3
    pixels = width * cam.scale
    half = max(1.0, (pixels + 1.0) / 2) / cam.scale
    for i, row in enumerate(marks.rows):
        if marks.groups[i] != i:
            continue
        for block, times in row.blocks(simplify=True):
            p = block.reshape(-1, 5)
            visible = (p[:, 4] > 0) & (abs(p[:, 0] - cam.cx) < radius) & (abs(p[:, 1] - cam.cy) < radius)
            if not visible.any():
                continue
            data = p[visible]
            a, b = data[:, :2], data[:, 2:4]
            normal = (b - a)[:, ::-1].copy()
            normal[:, 0] *= -1
            normal *= (half / np.maximum(1e-6, np.hypot(*normal.T)))[:, None]
            sides = np.repeat(normal[:, None], 2, axis=1)
            joins = (b[:-1] == a[1:]).all(axis=1)
            sides[:-1, 1][joins] = sides[1:, 0][joins] = (normal[:-1][joins] + normal[1:][joins]) * 0.5
            quad = np.empty((len(a), 4, 6), np.float32)
            quad[:, :, :2] = data[:, (0, 1, 2, 3, 2, 3, 0, 1)].reshape(-1, 4, 2)
            quad[:, :2, :2] += sides
            quad[:, 2:, :2] -= sides[:, ::-1]
            quad[:, :, 2] = (0, 0, 1, 1)
            quad[:, :, 3] = 1 / (half * cam.scale)
            quad[:, :, 4] = 0
            fade = np.tile(opacity(row.now - times), 4)[visible]
            quad[:, :, 5] = (fade * data[:, 4] * min(1.0, pixels))[:, None]
            yield quad.reshape(-1, 6)


class Hardware:
    def __init__(self):
        self.gl = None
        self.stats = {}

    def prepare(self, v):
        self.gl = g = Context()
        g.Viewport(0, 0, 1600, 900)
        g.Ortho(0, 1600, 900, 0, -1, 1)
        g.Enable(TEXTURE)
        self.car = g.program(gl_shaders.CAR)
        self.mark = g.program(gl_shaders.MARK_FRAGMENT, gl_shaders.MARK_VERTEX)
        self.lines = [np.ascontiguousarray(side, np.float32) for side in edges(v.art.track)]
        self.starts = np.ascontiguousarray(v.art.marks.reshape(-1, 2), np.float32)
        forest = v.art.forest
        for image in (*forest.levels.values(), forest.backdrop):
            g.upload(id(image), image)
        ground = forest.ground
        terrain = np.empty((ground.height, ground.width), np.uint8)
        for shift in range(4):
            dst = terrain[:, shift::4]
            dst[:] = (ground.data[:, : dst.shape[1]] >> (2 * shift)) & 3
        g.PixelStorei(0x0CF5, 1)
        g.texture("terrain", ground.width, ground.height, terrain.ctypes.data, 0x1903, nearest=True)
        if not v.art.gt3.load():
            raise RuntimeError("GT3 unavailable")
        for i, image in enumerate(v.art.gt3.images):
            g.upload(i, image, sprite=True)
        self.light = light = lighting.Lighting(v.art, True)
        self.beam = pygame.surfarray.array3d(light.beam)[:, :, 1]
        g.upload("flare", light.flare)
        g.upload("spill", light.brake_spill)
        g.upload("day", lighting.Lighting(v.art, False).beam)
        for enabled in (False, True):
            mask = pygame.Surface(light.beam.get_size(), pygame.SRCALPHA)
            mask.fill(lighting.AMBIENT)
            if enabled:
                mask.blit(light.beam, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
            # Padded border extends the ambient colour outside the beam.
            image = pygame.Surface((mask.get_width() + 2, mask.get_height() + 2), pygame.SRCALPHA)
            image.fill(lighting.AMBIENT)
            image.blit(mask, (1, 1))
            g.upload(("night", enabled), image)
        self.shadow = []
        for i, (_, _, w, h) in enumerate(REGIONS):
            self.shadow.append(np.zeros((h, w), np.int32))
            g.upload(("hud", i), pygame.Surface((w, h), pygame.SRCALPHA))
        v.prepare_hud(v.race.sessions[v.focus], 0.0, 0.0, 0.0, False)
        self.draw(v)
        self.present()

    def close(self):
        if self.gl is None:
            return
        from .window import set_app_icon

        try:
            self.gl.close()
        finally:
            self.gl = None
            # Replacing a GL window with set_mode alone retained ~210 MiB per
            # visit on AMD/SDL 2.28. Release video only, preserving audio/input.
            caption = pygame.display.get_caption()
            pygame.display.quit()
            pygame.display.init()
            set_app_icon()
            if caption:
                pygame.display.set_caption(*caption)

    def present(self):
        self.gl.check()
        pygame.display.flip()
        self.gl.check()

    def project(self, surface, cam, dx, dy, x, y, image, k, direct):
        w, h = image.get_size()
        centre = world_to_screen(cam, x + w / (2 * k), y - h / (2 * k))
        self.gl.quad(
            id(image), *centre, w * cam.scale / k, h * cam.scale / k, cam.phi, None if direct else ALPHA
        )

    def mesh(self, data, mode, width, colour):
        g = self.gl
        g.Color4ub(*colour[:3], 255)
        g.LineWidth(width)
        g.VertexPointer(2, 0x1406, data.strides[0], data.ctypes.data)
        g.DrawArrays(mode, 0, len(data))

    def road(self, art, cam, marks):
        g = self.gl
        g.Disable(TEXTURE)
        g.Enable(BLEND)
        g.BlendFunc(*ALPHA)
        g.Enable(0x0B20)  # line smoothing
        g.EnableClientState(0x8074)
        g.PushMatrix()
        g.Translatef(cam.W / 2, cam.H / 2, 0)
        g.Rotatef(math.degrees(cam.phi), 0, 0, 1)
        g.Scalef(cam.scale, -cam.scale, 1)
        g.Translatef(-cam.cx, -cam.cy, 0)
        self.mesh(self.starts[2:], 1, 1, (40, 40, 42))
        for line in self.lines:
            self.mesh(line, 2, 2, art.cfg.edge)
        self.mesh(self.starts[:2], 1, 3, art.cfg.start_line)
        g.Disable(0x0B20)
        g.Enable(TEXTURE)
        g.BindTexture(TEXTURE, g.textures["terrain"])
        g.UseProgram(self.mark[0])
        ground = art.forest.ground
        g.Uniform4f(
            self.mark[1], ground.left, ground.top, ground.scale / ground.width, -ground.scale / ground.height
        )
        g.EnableClientState(0x8076)
        for data in strips(marks, cam, art.cfg.wheel_width):
            g.VertexPointer(2, 0x1406, 24, data.ctypes.data)
            g.ColorPointer(4, 0x1406, 24, data.ctypes.data + 8)
            g.DrawArrays(7, 0, len(data))
        g.DisableClientState(0x8076)
        g.DisableClientState(0x8074)
        g.UseProgram(0)
        g.PopMatrix()
        g.Color4f(1, 1, 1, 1)

    def illuminate(self, cam, car, nose, rear, brake, night, headlights):
        g = self.gl
        x, y, a = car[:3]
        co, si = math.cos(a), math.sin(a)
        mid = nose + 55
        centre = world_to_screen(cam, x + mid * co, y + mid * si)
        if night:
            factor = max(1.0, (math.hypot(cam.W, cam.H) / cam.scale + 220) / 90)
            g.quad(
                ("night", headlights),
                *centre,
                110.4 * cam.scale * factor,
                90.4 * cam.scale * factor,
                cam.phi - a,
                MULTIPLY,
                factor,
            )
            if brake:
                pos = world_to_screen(cam, x + rear * co, y + rear * si)
                g.quad("spill", *pos, 8 * cam.scale, 8 * cam.scale, cam.phi - a + math.pi / 2, ADD)
        elif headlights:
            g.quad("day", *centre, 110 * cam.scale, 90 * cam.scale, cam.phi - a, ADD)
        if not headlights:
            return
        r = max(3, round(1.05 * cam.scale))
        for side in (-0.72, 0.72):
            pos = world_to_screen(cam, x + nose * co - side * si, y + nose * si + side * co)
            g.quad("flare", *pos, 2 * r, 2 * r, 0, ADD)
        if not night:
            return
        pts = self.light.reflectors
        dx, dy = pts[:, 0] - x, pts[:, 1] - y
        u = ((co * dx + si * dy - nose) * 5).astype(int)
        v = ((45 + si * dx - co * dy) * 5).astype(int)
        valid = (u >= 0) & (u < 550) & (v >= 0) & (v < 450)
        gain = self.beam[u[valid], v[valid]]
        g.Disable(TEXTURE)
        g.Disable(BLEND)
        r = max(1, round(cam.scale * 0.16))
        for point, intensity in zip(pts[valid], gain):
            if intensity <= 16:
                continue
            value = min(255, 95 + 2 * int(intensity))
            g.Color4ub(value, value, round(value * 0.83), 255)
            px, py = map(int, world_to_screen(cam, *point))
            g.Begin(6)
            for j in range(16):
                angle = j * math.pi / 8
                g.Vertex2f(px + r * math.cos(angle), py + r * math.sin(angle))
            g.End()
        g.Enable(TEXTURE)
        g.Color4f(1, 1, 1, 1)

    def cars(self, cam, state, p, length, brakes, focus, headlights):
        g = self.gl
        g.UseProgram(self.car[0])
        offset = (p.a - p.b) * 0.5
        width = max(2, min(4, round(length / 32)))
        q = 1 + 2 * (width + 2) / (length * 7 / 15)
        for i in draw._order(state, focus):
            if i != focus and np.array_equal(state[i, :3], state[focus, :3]):
                continue
            x, y, a = state[i, :3]
            pos = world_to_screen(cam, x + offset * math.cos(a), y + offset * math.sin(a))
            layer = int(brakes[i] > 0) + 2 * int(headlights and i == focus)
            g.Color4ub(*pygame.Color(draw.PRACTICE_COLORS[i]))
            g.Uniform4f(self.car[1], 0, 0, width, 1 if i == focus else 128 / 255)
            g.quad(layer, *pos, q * length * 7 / 15, q * length, cam.phi - a + math.pi / 2, (1, 771), q)
        g.UseProgram(0)
        g.Color4f(1, 1, 1, 1)

    def world(
        self,
        surface,
        art,
        session,
        cam,
        steer,
        *,
        params,
        brakes,
        tyre_marks,
        night,
        headlights,
        focus,
        **kwargs,
    ):
        g = self.gl
        g.check()
        g.Enable(0x0C11)
        g.Scissor(0, 900 - 39 - cam.H, cam.W, cam.H)
        g.PushMatrix()
        g.Translatef(0, 39, 0)
        art.forest.draw(None, cam, project=self.project)
        self.road(art, cam, tyre_marks)
        if night or headlights:
            nose = (params.a - params.b + art.cfg.body_length) / 2
            self.illuminate(
                cam,
                session.state[focus],
                nose,
                nose - art.cfg.body_length,
                brakes[focus] > 0,
                night,
                headlights,
            )
        self.cars(cam, session.state, params, art.cfg.body_length * cam.scale, brakes, focus, headlights)
        g.PopMatrix()
        g.Disable(0x0C11)
        g.Flush()

    def overlay(self, surface):
        g = self.gl
        pixels = np.frombuffer(surface.get_buffer(), np.int32).reshape(900, 1600)
        size = 0
        g.PixelStorei(0x0CF2, 1600)
        for i, (x, y, w, h) in enumerate(REGIONS):
            dst = self.shadow[i]
            src = pixels[y : y + h, x : x + w]
            l, t, r, d = cv2.boundingRect(cv2.compare(src, dst, cv2.CMP_NE))
            key = ("hud", i)
            if r:
                dst[t : t + d, l : l + r] = src[t : t + d, l : l + r]
                size += r * d * 4
                g.BindTexture(TEXTURE, g.textures[key])
                g.TexSubImage2D(TEXTURE, 0, l, t, r, d, BGRA, 0x1401, src.ctypes.data + (1600 * t + l) * 4)
            g.quad(key, x + w / 2, y + h / 2, w, h, 0, None if i < 3 else ALPHA)
        g.PixelStorei(0x0CF2, 0)
        self.stats["bytes"] = size
        g.check()

    def draw(self, v):
        v.draw_world(self.world)
        start = perf_counter()
        v.surface.fill(0, v.dashboard.layout.world)
        v.draw_overlay()
        ready = perf_counter()
        self.stats["hud_ms"] = 1000 * (ready - start)
        if v.audio is None:
            self.finish_overlay(v.surface)

    def finish_overlay(self, surface):
        start = perf_counter()
        try:
            self.overlay(surface)
        except cv2.error as error:
            raise RuntimeError("HUD transfer failed") from error
        self.stats["transfer_ms"] = 1000 * (perf_counter() - start)
