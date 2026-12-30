"""Interactive illumination. All distances in the two light maps are metres."""
import math
from dataclasses import replace

import numpy as np
import pygame

from racing.physics import state as st
from racing.track import pose_at
from .camera import world_to_screen
from .projection import WorldProjection

BEAM_PPM = 5
MAP_PPM = 2
REAR_PPM = 32
AMBIENT = (50, 61, 93)


def _beam(day):
    # Local +X is forward. Each lamp has a narrow core and wide spill for hairpins.
    x = (np.arange(110 * BEAM_PPM, dtype=np.float32) + .5) / BEAM_PPM
    y = (np.arange(90 * BEAM_PPM, dtype=np.float32) + .5) / BEAM_PPM - 45
    x = x[:, None]
    light = np.zeros((len(x), len(y)), np.float32)
    for side in (-1, 1):
        lateral = y - side * (.72 + .075 * x)
        core = np.exp(-np.square(lateral / (.38 + .17 * x)))
        spill = np.exp(-np.square(lateral / (1.3 + .62 * x)))
        light += core * .78 + spill * .42 * np.exp(-np.square(x / 46))
    fade = np.clip((106 - x) / 80, 0, 1)
    light *= fade * fade * (3 - 2 * fade)
    light *= np.clip(x / .45, 0, 1) * np.clip((45 - abs(y)) / 12, 0, 1)
    tint = (26, 29, 32) if day else (164, 170, 179)
    image = pygame.Surface(light.shape, pygame.SRCALPHA)
    image.fill("black")
    pygame.surfarray.pixels3d(image)[:] = np.minimum(light[..., None] * tint, 255)
    return image


def _glow(r, color):
    d = (np.arange(-r, r, dtype=np.float32) + .5) / r
    falloff = np.maximum(0, 1 - d[:, None]**2 - d**2)**2
    return pygame.surfarray.make_surface((falloff[..., None] * color).astype(np.uint8))


def _rear_spill():
    """Two soft pools in the car frame, centred on the rear bumper."""
    axis = (np.arange(-4*REAR_PPM, 4*REAR_PPM, dtype=np.float32) + .5) / REAR_PPM
    back = axis[None, :]
    # Short falloff towards the body, slightly wider spill behind the car.
    depth = np.where(back < 0, .45, 1.65)
    spread = .66 + .3*np.maximum(back, 0)
    gain = sum(np.exp(-((axis[:, None]-side)/spread)**2) for side in (-.68, .68))
    gain *= np.exp(-(back/depth)**2)
    return pygame.surfarray.make_surface((gain[..., None]*(86, 5, 3)).astype(np.uint8))


class Lighting(WorldProjection):
    """Owned by one TrackArt. Never created for training or frame_array."""

    def __init__(self, art, night):
        try:
            import cv2
        except (ImportError, OSError):
            pass
        else:
            self._cv = cv2
        self.night = night
        self.beam = _beam(not night)
        self.flare = _glow(24, (90, 102, 120))
        self.halo = _glow(32, (42, 55, 74))
        self.static = self.mask = None
        self.reflectors = self.lamps = None
        if not night:
            return
        self.brake_spill = _rear_spill()
        track = art.track
        scene = art.stadium or art.circle
        if scene:
            # Extend beyond the scenery to let each pool fall off before the map ends.
            self.origin = scene.left - 32, scene.top + 32
            size = (scene.width + 64) * MAP_PPM, (scene.height + 64) * MAP_PPM
            self.static = pygame.Surface(size, pygame.SRCALPHA)
            self.static.fill("black")
            lamps = []

            def pool(x, y, radius, color, fixture=False):
                pos = round((x-self.origin[0])*MAP_PPM), round((self.origin[1]-y)*MAP_PPM)
                stamp = _glow(round(radius*MAP_PPM), color)
                self.static.blit(stamp, stamp.get_rect(center=pos), special_flags=pygame.BLEND_RGB_ADD)
                if fixture:
                    lamps.append((x, y))

            if art.stadium:
                for x in range(-84, 85, 42):
                    pool(x, -15, 44, (193, 194, 187), True)
                    pool(x, track.y.max()+15, 26, (64, 77, 89), True)
                    pool(x, 14, 33, (145, 127, 95))
                    pool(x, -30, 30, (95, 92, 83))
                # Illuminate the runoffs from outside each bend.
                bends = np.flatnonzero(track.kappa > 0)
                for turn in np.split(bends, np.flatnonzero(np.diff(bends) > 1)+1):
                    for i in np.linspace(0, len(turn)-1, 5, dtype=int):
                        distance = track.s[turn[i]]
                        x, y, _ = pose_at(track, distance, -16., 0.)
                        pool(x, y, 42, (175, 186, 198))
                        lamps.append(pose_at(track, distance, -44., 0.)[:2])
            else:
                radius = track.L / math.tau
                left, right = track.w_left.max(), track.w_right.max()
                if track.kappa[0] < 0:
                    left, right = right, left
                inner, outer = radius - left, radius + right
                angles = np.radians(np.arange(0, 360, 10))
                unit = np.column_stack((np.cos(angles), np.sin(angles)))
                self.reflectors = np.vstack((unit*(inner-1), unit*(outer+1)))
                for x, y in unit[2::9] * (outer+12):
                    pool(x, y, 38, (126, 142, 156), True)
                if inner >= 35:
                    for y in (-7, 7):
                        pool(19-inner, y, 22, (155, 136, 108), True)
            self.lamps = np.array(lamps)
        elif art.forest:
            s = np.arange(0., track.L, 9.)
            self.reflectors = np.vstack([
                np.column_stack(pose_at(track, s, side*(np.interp(s, track.s, widths)+5.8), 0.)[:2])
                for side, widths in ((1, track.w_left), (-1, track.w_right))
            ])

    def _layer(self, cam, origin, image, ppm):
        self.layer.fill("black")
        radius = math.hypot(cam.W, cam.H) / (2 * cam.scale)
        self._project(self.layer, cam, radius, radius, *origin, image, ppm, True)
        self.mask.blit(self.layer, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    def draw(self, surface, cam, car, nose, headlights):
        size = cam.W, cam.H
        if self.mask is None or self.full.get_size() != size:
            self.full = pygame.Surface(size, pygame.SRCALPHA)
            self.mask = pygame.Surface(((cam.W+2)//3, (cam.H+2)//3), pygame.SRCALPHA)
            self.layer = self.mask.copy()
            self.buffer = None
        w, h = self.mask.get_size()
        small = replace(cam, W=w, H=h, scale=cam.scale/3)
        self.mask.fill(AMBIENT if self.night else (0, 0, 0))
        if self.static:
            self._layer(small, self.origin, self.static, MAP_PPM)
        if headlights:
            heading = car[st.PSI]
            c, s = math.cos(heading), math.sin(heading)
            dx, dy = cam.cx-car[st.X], cam.cy-car[st.Y]
            local = replace(small, cx=c*dx+s*dy-nose, cy=c*dy-s*dx, phi=cam.phi-heading)
            self._layer(local, (0, 45), self.beam, BEAM_PPM)
        self._blend(surface, size)
        if headlights:
            r = max(3, round(1.05 * cam.scale))
            flare = pygame.transform.smoothscale(self.flare, (2*r, 2*r))
            for side in (-.72, .72):
                x = car[st.X] + nose*c - side*s
                y = car[st.Y] + nose*s + side*c
                p = world_to_screen(cam, x, y)
                surface.blit(flare, flare.get_rect(center=p), special_flags=pygame.BLEND_RGB_ADD)
        if self.lamps is not None:
            self._fixtures(surface, cam, self.lamps, True)
        if headlights and self.reflectors is not None:
            self._fixtures(surface, cam, self.reflectors, False)

    def draw_brake_spill(self, surface, cam, car, rear):
        heading = car[st.PSI]
        centre = world_to_screen(cam, car[st.X] + rear*math.cos(heading),
                                 car[st.Y] + rear*math.sin(heading))
        angle = math.degrees(heading - cam.phi) - 90
        image = pygame.transform.rotozoom(self.brake_spill, angle, cam.scale/REAR_PPM)
        surface.blit(image, image.get_rect(center=centre), special_flags=pygame.BLEND_RGB_ADD)

    def _blend(self, surface, size):
        if self._cv is None:
            pygame.transform.smoothscale(self.mask, size, self.full)
        else:
            light = self._pixels(self.full)
            self._cv.resize(self._pixels(self.mask), size, dst=light)
            # Respect the world clip and the display's larger row pitch. Avoid
            # touching alpha on transparent surfaces used by other consumers.
            w, h = size
            if (surface.get_bytesize() == 4 and not surface.get_masks()[3]
                    and surface.get_masks()[:3] == self.full.get_masks()[:3]
                    and surface.get_clip().contains((0, 0, w, h))):
                pixels = pygame.surfarray.pixels2d(surface)[:w, :h].T
                dst = pixels.view(np.uint8).reshape(h, w, 4)
                if self.night:
                    self._cv.multiply(dst, light, dst=dst, scale=1/255)
                else:
                    self._cv.add(dst, light, dst=dst)
                return
        blend = pygame.BLEND_RGB_MULT if self.night else pygame.BLEND_RGB_ADD
        surface.blit(self.full, (0, 0), special_flags=blend)

    def _fixtures(self, surface, cam, points, lamp):
        x, y = world_to_screen(cam, *points.T)
        visible = (x >= 0) & (x < cam.W) & (y >= 0) & (y < cam.H)
        r = max(1, round(cam.scale * (.55 if lamp else .16)))
        if lamp:
            halo = pygame.transform.smoothscale(self.halo, (12*r, 12*r))
        for u, v in zip(x[visible], y[visible]):
            p = int(u), int(v)
            if lamp:
                surface.blit(halo, halo.get_rect(center=p), special_flags=pygame.BLEND_RGB_ADD)
                pygame.draw.circle(surface, (234, 249, 255), p, r)
            else:
                gain = self.layer.get_at((p[0]//3, p[1]//3)).g
                if gain > 16:
                    value = min(255, 95 + gain * 2)
                    pygame.draw.circle(surface, (value, value, round(value*.83)), p, r)


def diagnostic_lamps(surface, cam, car, nose, cfg, headlights, braking):
    if not (headlights or braking):
        return
    c, s = math.cos(car[st.PSI]), math.sin(car[st.PSI])
    rear = nose - .96 * cfg.body_length
    for side in (-1, 1):
        offset = side * cfg.body_width * .33
        if headlights:
            front = nose - .11 * cfg.body_length
            x, y = world_to_screen(cam, car[st.X]+front*c-offset*s, car[st.Y]+front*s+offset*c)
            pygame.draw.circle(surface, (224, 245, 255), (round(x), round(y)), max(1, round(.15*cam.scale)))
        x, y = world_to_screen(cam, car[st.X]+rear*c-offset*s, car[st.Y]+rear*s+offset*c)
        pygame.draw.circle(surface, (255, 74, 46) if braking else (171, 13, 30),
                           (round(x), round(y)), max(1, round(.15*cam.scale)))
