"""Small, context-local Windows OpenGL compatibility binding for Practice only."""

import ctypes as c
import math
import sys

U, I, F, P = c.c_uint, c.c_int, c.c_float, c.c_void_p
TEXTURE = 0x0DE1
BLEND = 0x0BE2
ALPHA = (0x0302, 0x0303)
ADD = (1, 1)
MULTIPLY = (0x0306, 0)
BGRA = 0x80E1


class Context:
    def __init__(self):
        if sys.platform != "win32":
            raise RuntimeError("Requires Windows GL")
        self.lib = c.WinDLL("opengl32.dll", winmode=0x800)
        self.lib.wglGetProcAddress.restype = P
        self.lib.wglGetProcAddress.argtypes = [c.c_char_p]
        self.lib.wglGetCurrentContext.restype = P
        self.handle = self.lib.wglGetCurrentContext()
        if not self.handle:
            raise RuntimeError("Missing context")
        self.textures = {}
        self.programs = []
        self._bind()
        self.device = tuple(
            (self.GetString(k) or b"").decode("ascii", "replace") for k in (0x1F00, 0x1F01, 0x1F02)
        )
        renderer = self.device[1].lower()
        if not all(self.device) or any(
            t in renderer
            for t in ("gdi generic", "llvmpipe", "softpipe", "software", "swiftshader", "swrast")
        ):
            raise RuntimeError(str(self.device))
        self.check()

    def _bind(self):
        # Reject the non-null failure sentinels returned by some WGL drivers.
        types = {"u": U, "i": I, "f": F, "d": c.c_double, "b": c.c_ubyte, "p": P, "s": c.c_char_p}
        signatures = {
            "GetError": "u",
            "GetString": "su",
            "Viewport": "-iiii",
            "Ortho": "-dddddd",
            "Scissor": "-iiii",
            "Enable": "-u",
            "Disable": "-u",
            "BlendFunc": "-uu",
            "GenTextures": "-ip",
            "DeleteTextures": "-ip",
            "BindTexture": "-uu",
            "TexParameteri": "-uui",
            "TexImage2D": "-uiiiiiuup",
            "TexSubImage2D": "-uiiiiiuup",
            "PixelStorei": "-ui",
            "Begin": "-u",
            "End": "-",
            "Vertex2f": "-ff",
            "TexCoord2f": "-ff",
            "Color4ub": "-bbbb",
            "Color4f": "-ffff",
            "MatrixMode": "-u",
            "LoadIdentity": "-",
            "PushMatrix": "-",
            "PopMatrix": "-",
            "Translatef": "-fff",
            "Rotatef": "-ffff",
            "Scalef": "-fff",
            "LineWidth": "-f",
            "EnableClientState": "-u",
            "DisableClientState": "-u",
            "VertexPointer": "-iuip",
            "ColorPointer": "-iuip",
            "DrawArrays": "-uii",
            "Flush": "-",
            "Finish": "-",
            "GenerateMipmap": "-u",
            "CreateShader": "uu",
            "ShaderSource": "-uipp",
            "CompileShader": "-u",
            "GetShaderiv": "-uup",
            "GetShaderInfoLog": "-uipp",
            "DeleteShader": "-u",
            "CreateProgram": "u",
            "AttachShader": "-uu",
            "LinkProgram": "-u",
            "GetProgramiv": "-uup",
            "DeleteProgram": "-u",
            "UseProgram": "-u",
            "GetUniformLocation": "ius",
            "Uniform4f": "-iffff",
        }
        for name, signature in signatures.items():
            symbol = "gl" + name
            result = types.get(signature[0])
            args = [types[key] for key in signature[1:]]
            fn = getattr(self.lib, symbol, None)
            if fn is None:
                addr = self.lib.wglGetProcAddress(symbol.encode())
                if addr in (None, 1, 2, 3, P(-1).value):
                    raise RuntimeError(symbol)
                fn = c.WINFUNCTYPE(result, *args)(addr)
            else:
                fn.restype, fn.argtypes = result, args
            setattr(self, name, fn)

    def current(self):
        return self.handle and self.lib.wglGetCurrentContext() == self.handle

    def check(self):
        if not self.current():
            raise RuntimeError("Context lost")
        code = self.GetError()
        if code:
            if code == 0x0507:
                self.handle = None
            raise RuntimeError(f"OpenGL error {code:#x}")

    def program(self, fragment, vertex=None):
        program = self.CreateProgram()
        self.programs.append(program)
        ok = I()
        for kind, body in [(0x8B31, vertex), (0x8B30, fragment)]:
            if not body:
                continue
            shader = self.CreateShader(kind)
            try:
                source = c.c_char_p(body.encode("ascii"))
                self.ShaderSource(shader, 1, c.byref(source), None)
                self.CompileShader(shader)
                self.GetShaderiv(shader, 0x8B81, c.byref(ok))
                if not ok.value:
                    msg = c.create_string_buffer(2048)
                    self.GetShaderInfoLog(shader, len(msg), None, msg)
                    raise RuntimeError(msg.value)
                self.AttachShader(program, shader)
            finally:
                self.DeleteShader(shader)
        self.LinkProgram(program)
        self.GetProgramiv(program, 0x8B82, c.byref(ok))
        location = self.GetUniformLocation(program, b"params")
        if not ok.value or location < 0:
            raise RuntimeError("GL shader link failed")
        self.check()
        return program, location

    def texture(self, key, w, h, pixels, fmt=BGRA, *, sprite=False, nearest=False):
        idx = U()
        self.GenTextures(1, c.byref(idx))
        self.textures[key] = idx
        self.BindTexture(TEXTURE, idx)
        for param in (0x2800, 0x2801):
            self.TexParameteri(TEXTURE, param, 0x2600 if nearest else 0x2601)
        for param in (0x2802, 0x2803):
            self.TexParameteri(TEXTURE, param, 0x812D if sprite else 0x812F)
        # RED terrain indices, or RGBA8 colour images.
        self.TexImage2D(TEXTURE, 0, 0x8229 if nearest else 0x8058, w, h, 0, fmt, 0x1401, pixels)
        if sprite:
            self.GenerateMipmap(TEXTURE)
            self.TexParameteri(TEXTURE, 0x2801, 0x2703)
        self.check()

    def upload(self, key, image, sprite=False):
        if image.get_pitch() != 4 * image.get_width():
            raise RuntimeError("Unsupported texture layout")
        fmt = BGRA if image.get_masks()[0] == 0xFF0000 else 0x1908
        self.texture(key, *image.get_size(), image._pixels_address, fmt, sprite=sprite)

    def quad(self, key, x, y, w, h, angle=0, blend=None, zoom=1.0):
        if blend:
            self.Enable(BLEND)
            self.BlendFunc(*blend)
        else:
            self.Disable(BLEND)
        self.BindTexture(TEXTURE, self.textures[key])
        co, si = math.cos(angle), math.sin(angle)
        self.Begin(7)
        for u, v in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
            self.TexCoord2f(0.5 + zoom * u, 0.5 + zoom * v)
            self.Vertex2f(x + co * w * u - si * h * v, y + si * w * u + co * h * v)
        self.End()

    def close(self):
        if self.current():
            self.UseProgram(0)
            for idx in reversed(self.textures.values()):
                self.DeleteTextures(1, c.byref(idx))
            for program in reversed(self.programs):
                self.DeleteProgram(program)
        self.handle = None
        self.programs.clear()
        self.textures.clear()
