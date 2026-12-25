"""OpenGL drawing primitives: spheres, lines and points.

Inputs are in view space (camera-relative) as float32, computed from the
simulation's double-precision state. A logarithmic depth buffer covers
metres to light-hours in one pass.
"""
import moderngl
import numpy as np

_DEPTH = """
const float FAR_LOG = 47.0;  // log2(1.4e14 m)
float log_depth(float z) { return clamp(log2(1.0 + max(z, 0.0)) / FAR_LOG, 0.0, 1.0); }
"""

_SPHERE_VS = """#version 330
out vec2 ndc;
void main() { ndc = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0); gl_Position = vec4(ndc, 0.0, 1.0); }
"""

# Exact ray-sphere intersection in units of the body's radius.
_SPHERE_FS = """#version 330
in vec2 ndc; out vec4 frag;
uniform vec2 tan_half; uniform vec3 center; uniform float radius;
uniform vec3 color; uniform vec3 sun; uniform float emissive; uniform mat3 body_axes; uniform float pixel;
""" + _DEPTH + """
void main() {
    vec3 d = normalize(vec3(ndc * tan_half, 1.0));
    float b = dot(center, d);
    vec3 off = center - b * d;
    float q = dot(off, off);
    float edge = sqrt(q), w = max(pixel * b, 1e-7);
    float cover = clamp((1.0 - edge) / w + 0.5, 0.0, 1.0);
    if (cover <= 0.0 || b < 0.0) discard;
    float t = b - sqrt(max(1.0 - q, 0.0));
    vec3 n = normalize(t * d - center);
    float mu = dot(n, sun);
    float light = mix(max(mu, 0.0) * 0.95 + 0.035, 1.0, emissive);
    vec3 g = body_axes * n;                        // body-fixed coordinates
    float lat = degrees(asin(clamp(g.z, -1.0, 1.0))), lon = degrees(atan(g.y, g.x));
    vec2 grid = vec2(lat, lon) / 15.0, dg = vec2(fwidth(lat), min(fwidth(lon), 5.0)) / 15.0 + 1e-6;
    vec2 near = abs(fract(grid - 0.5) - 0.5) / dg;
    float line = (1.0 - min(min(near.x, near.y) / 1.2, 1.0)) * (1.0 - emissive);
    line *= smoothstep(0.5, 0.1, max(dg.x, dg.y));
    float meridian = (1.0 - min(abs(lon) / 15.0 / dg.y / 1.6, 1.0)) * (1.0 - emissive);
    vec3 c = color * light * (emissive > 0.5 ? 0.75 + 0.35 * dot(n, -d) : 1.0);
    c += (0.10 + 0.25 * light) * line * vec3(0.55, 0.75, 0.9) + 0.35 * meridian * vec3(0.9, 0.6, 0.3) * line;
    frag = vec4(c, cover);
    gl_FragDepth = log_depth(t * d.z * radius);
}
"""

_LINE_VS = """#version 330
in vec3 pos; in vec4 color; out vec3 v; out vec4 c;
void main() { v = pos; c = color; }
"""

# Expands each segment to a screen-space quad after clipping it to the near plane.
_LINE_GS = """#version 330
layout(lines) in; layout(triangle_strip, max_vertices = 4) out;
in vec3 v[]; in vec4 c[]; out vec4 col; out float side; noperspective out float depth;
uniform vec2 focal; uniform vec2 half_size; uniform float width; uniform float near;
""" + _DEPTH + """
void main() {
    vec3 a = v[0], b = v[1]; vec4 ca = c[0], cb = c[1];
    if (a.z < near && b.z < near) return;
    if (a.z < near) { float s = (near - a.z) / (b.z - a.z); a = mix(a, b, s); ca = mix(ca, cb, s); }
    if (b.z < near) { float s = (near - b.z) / (a.z - b.z); b = mix(b, a, s); cb = mix(cb, ca, s); }
    vec2 pa = a.xy / a.z * focal, pb = b.xy / b.z * focal;   // pixels
    vec2 dir = pb - pa; float len = length(dir);
    dir = len > 1e-4 ? dir / len : vec2(1.0, 0.0);
    vec2 n = vec2(-dir.y, dir.x) * (width * 0.5 + 1.0);
    for (int i = 0; i < 4; i++) {
        bool first = i < 2; float s = (i % 2 == 0) ? 1.0 : -1.0;
        gl_Position = vec4(((first ? pa : pb) + n * s) / half_size, 0.0, 1.0);
        col = first ? ca : cb; side = s * (width * 0.5 + 1.0);
        depth = log_depth(first ? a.z : b.z);
        EmitVertex();
    }
    EndPrimitive();
}
"""

_LINE_FS = """#version 330
in vec4 col; in float side; noperspective in float depth; out vec4 frag; uniform float width;
void main() {
    float a = clamp(width * 0.5 + 0.5 - abs(side), 0.0, 1.0);
    if (a * col.a <= 0.003) discard;
    frag = vec4(col.rgb, col.a * a); gl_FragDepth = depth;
}
"""

_POINT_VS = """#version 330
in vec3 pos; in vec4 color; out vec4 col; uniform vec2 focal; uniform vec2 half_size; uniform float size;
""" + _DEPTH + """
void main() {
    col = color; gl_PointSize = size;
    if (pos.z <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    gl_Position = vec4(pos.xy / pos.z * focal / half_size, log_depth(pos.z) * 2.0 - 1.0, 1.0);
}
"""

_POINT_FS = """#version 330
in vec4 col; out vec4 frag;
void main() { float r = length(gl_PointCoord - 0.5) * 2.0; frag = vec4(col.rgb, col.a * smoothstep(1.0, 0.4, r)); }
"""


class Renderer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.sphere = ctx.program(vertex_shader=_SPHERE_VS, fragment_shader=_SPHERE_FS)
        self.line = ctx.program(vertex_shader=_LINE_VS, geometry_shader=_LINE_GS, fragment_shader=_LINE_FS)
        self.point = ctx.program(vertex_shader=_POINT_VS, fragment_shader=_POINT_FS)
        self.empty = ctx.vertex_array(self.sphere, [])
        self._buffers = {}

    def begin(self, target, cam):
        target.use()
        self.ctx.viewport = (0, 0, cam.width, cam.height)
        self.ctx.enable_only(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.ctx.depth_func = "<="
        target.clear(0.012, 0.017, 0.028, 1.0, depth=1.0)
        self.cam = cam

    def draw_sphere(self, center_view, radius, color, sun_view, axes_view, emissive=False):
        """`axes_view` rows are the body-fixed axes expressed in view space."""
        cam, p = self.cam, self.sphere
        p["tan_half"] = cam.width / 2 / cam.focal, cam.height / 2 / cam.focal
        p["center"] = tuple(center_view / radius)
        p["radius"], p["color"], p["sun"] = radius, tuple(color), tuple(sun_view)
        p["emissive"], p["pixel"] = float(emissive), 1.0 / cam.focal
        p["body_axes"].write(np.asarray(axes_view, "f4").T.tobytes())
        self.empty.render(moderngl.TRIANGLES, vertices=3)

    def _upload(self, key, program, data):
        raw = data.astype("f4").tobytes()
        buf, vao = self._buffers.get(key, (None, None))
        if buf is None or buf.size < len(raw):
            if buf:
                vao.release(), buf.release()
            buf = self.ctx.buffer(reserve=max(len(raw) * 2, 4096), dynamic=True)
            vao = self.ctx.vertex_array(program, [(buf, "3f 4f", "pos", "color")])
            self._buffers[key] = buf, vao
        buf.write(raw)
        return vao

    def draw_lines(self, segments, width=1.3):
        """`segments`: rows of [view xyz, rgba]; consecutive pairs of rows form segments."""
        if not len(segments):
            return
        cam, p = self.cam, self.line
        p["focal"], p["half_size"] = (cam.focal, cam.focal), (cam.width / 2, cam.height / 2)
        p["width"], p["near"] = width, max(cam.distance * 1e-5, 0.05)
        self._upload("lines", p, segments).render(moderngl.LINES, vertices=len(segments))

    def draw_points(self, points, size=2.0):
        if not len(points):
            return
        cam, p = self.cam, self.point
        p["focal"], p["half_size"], p["size"] = (cam.focal, cam.focal), (cam.width / 2, cam.height / 2), size
        self._upload("points", p, points).render(moderngl.POINTS, vertices=len(points))
