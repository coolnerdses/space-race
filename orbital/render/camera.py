"""Orbiting camera. All maths is in double precision and camera-relative.

Distances are never scaled: an object is drawn exactly where the simulation
says it is. Bodies too small to see get a fixed-size marker instead of an
exaggerated radius.
"""
import math

import numpy as np


class Camera:
    def __init__(self):
        self.yaw, self.pitch = -1.9, 0.5
        self.distance = self.target_distance = 5e11
        self.min_distance, self.max_distance = 20.0, 3e13
        self.fov = math.radians(45)
        self.pan = np.zeros(3)     # user offset from the focus, m
        self._glide = np.zeros(3)  # decaying offset after a change of focus
        self.set_view(np.zeros(3), None, 1600, 900)

    def set_view(self, focus, distance, width, height):
        if distance is not None:
            self.distance = self.target_distance = distance
        cp, sp, cy, sy = math.cos(self.pitch), math.sin(self.pitch), math.cos(self.yaw), math.sin(self.yaw)
        out = np.array([cp * cy, cp * sy, sp])
        self.forward, self.right = -out, np.array([-sy, cy, 0.0])
        self.up = np.cross(self.right, self.forward)
        self.width, self.height = max(width, 1), max(height, 1)
        self.focal = self.height / 2 / math.tan(self.fov / 2)  # pixels
        self.pos = np.asarray(focus, float) + self.pan + self._glide + out * self.distance

    def update(self, dt):
        """Ease towards the requested zoom and focus (real time, not simulated time)."""
        k = 1 - math.exp(-10 * dt)
        self.distance *= (self.target_distance / self.distance) ** k
        self._glide *= 1 - k

    def refocus(self, old, new):
        """Start a glide so that changing focus does not jump."""
        self._glide = self._glide + self.pan + np.asarray(old, float) - np.asarray(new, float)
        self.pan = np.zeros(3)

    def rotate(self, dx, dy):
        self.yaw -= dx * 0.005
        self.pitch = min(1.55, max(-1.55, self.pitch + dy * 0.005))

    def zoom(self, clicks):
        self.target_distance = min(self.max_distance, max(self.min_distance, self.target_distance * 0.82 ** clicks))

    def drag(self, dx, dy):
        self.pan = self.pan + (-dx * self.right + dy * self.up) * self.distance / self.focal

    def view(self, points):
        """World points to view space [right, up, depth], in metres."""
        return (np.asarray(points, float) - self.pos) @ np.array([self.right, self.up, self.forward]).T

    def project(self, points):
        """World points to [screen x, screen y, depth]; depth < 0 is behind the camera."""
        v = self.view(points)
        z = np.where(np.abs(v[:, 2]) < 1e-9, 1e-9, v[:, 2])
        return np.stack([self.width / 2 + v[:, 0] / z * self.focal, self.height / 2 - v[:, 1] / z * self.focal, v[:, 2]], 1)
