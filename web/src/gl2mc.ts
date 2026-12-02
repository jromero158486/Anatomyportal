// WebGL2 has no compute shaders: a fragment shader classifies 4 z-slices of cells per pass into an
// RGBA8 target (one cube case per channel), read back; triangles are then emitted on the CPU.
import { emitCell, VERT_MAP, type Vec3 } from "./mc";

const VS = `#version 300 es
void main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0); }`;
const FS = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler3D;
uniform sampler3D u_field;
uniform int u_k0;
uniform int u_nz;
uniform float u_iso;
const int VMAP[8] = int[8](${VERT_MAP.join(", ")});
out vec4 o;
float caseOf(ivec3 g) {
  int idx = 0;
  for (int b = 0; b < 8; b++) {
    int c = VMAP[b];
    if (texelFetch(u_field, g + ivec3(c & 1, (c >> 1) & 1, c >> 2), 0).r >= u_iso) idx |= 1 << b;
  }
  return float(idx) / 255.0;
}
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 r = vec4(0.0);
  for (int s = 0; s < 4; s++) if (u_k0 + s < u_nz - 1) r[s] = caseOf(ivec3(p, u_k0 + s));
  o = r;
}`;

export type Gl2Timing = { uploadMs: number; classifyMs: number; emitMs: number; totalMs: number };

export class Gl2MarchingCubes {
  private constructor(
    private readonly gl: WebGL2RenderingContext,
    private readonly prog: WebGLProgram,
    readonly renderer: string,
  ) {}

  static create(): Gl2MarchingCubes | null {
    const gl = document.createElement("canvas").getContext("webgl2");
    if (!gl) return null;
    const sh = (type: number, src: string) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? "shader");
      return s;
    };
    const prog = gl.createProgram()!;
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog) ?? "link");
    return new Gl2MarchingCubes(gl, prog, String(gl.getParameter(gl.RENDERER)));
  }

  run(field: Float32Array, size: Vec3, iso = 0.5): { soup: Float32Array; ms: Gl2Timing } {
    const gl = this.gl;
    const [nx, ny, nz] = size;
    const [w, h] = [nx - 1, ny - 1];
    const t0 = performance.now();
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_3D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.R32F, nx, ny, nz, 0, gl.RED, gl.FLOAT, field);
    const target = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, target);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, w, h);
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, target, 0);
    gl.useProgram(this.prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_3D, tex);
    gl.uniform1i(gl.getUniformLocation(this.prog, "u_field"), 0);
    gl.uniform1i(gl.getUniformLocation(this.prog, "u_nz"), nz);
    gl.uniform1f(gl.getUniformLocation(this.prog, "u_iso"), iso);
    gl.viewport(0, 0, w, h);
    gl.finish();
    const t1 = performance.now();
    const cases = new Uint8Array(w * h * (nz - 1));
    const px = new Uint8Array(4 * w * h);
    const k0Loc = gl.getUniformLocation(this.prog, "u_k0");
    for (let k0 = 0; k0 < nz - 1; k0 += 4) {
      gl.uniform1i(k0Loc, k0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
      for (let s = 0; s < 4 && k0 + s < nz - 1; s++) {
        const off = w * h * (k0 + s);
        for (let q = 0; q < w * h; q++) cases[off + q] = px[4 * q + s];
      }
    }
    const t2 = performance.now();
    const out: number[] = [];
    for (let k = 0; k < nz - 1; k++)
      for (let j = 0; j < h; j++)
        for (let i = 0; i < w; i++) {
          const idx = cases[i + w * (j + h * k)];
          if (idx !== 0 && idx !== 255) emitCell(field, size, i, j, k, idx, iso, out);
        }
    const soup = Float32Array.from(out);
    const t3 = performance.now();
    gl.deleteTexture(tex);
    gl.deleteTexture(target);
    gl.deleteFramebuffer(fb);
    return { soup, ms: { uploadMs: t1 - t0, classifyMs: t2 - t1, emitMs: t3 - t2, totalMs: t3 - t0 } };
  }
}
