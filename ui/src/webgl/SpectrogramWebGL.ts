import type { ColormapId, SpectrogramTile } from '../types/soniclet';

const COLORMAP_INDEX: Record<ColormapId, number> = {
  viridis: 0,
  magma: 1,
  inferno: 2,
  plasma: 3,
  ocean: 4,
  grayscale: 5,
  inverted_gray: 6,
};

const VERT_SRC = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

const FRAG_SRC = `#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_tex;
uniform sampler2D u_underlayTex;
uniform sampler2D u_altTex;
uniform int u_hasUnderlay;
uniform int u_hasAltTex;
uniform float u_splitX;
uniform float u_minDb;
uniform float u_maxDb;
uniform float u_altMinDb;
uniform float u_altMaxDb;
uniform float u_brightness;
uniform float u_contrast;
uniform int u_colormap;
uniform int u_logFreq;
uniform int u_texYScale;
uniform float u_texRows;
uniform float u_fMin;
uniform float u_fMax;
uniform float u_freqMinNorm;
uniform float u_freqMaxNorm;
uniform vec2 u_uvOffset;
uniform vec2 u_uvScale;
uniform vec2 u_underlayUvOffset;
uniform vec2 u_underlayUvScale;
uniform vec2 u_altUvOffset;
uniform vec2 u_altUvScale;

vec3 viridis(float t) {
  const vec3 c0 = vec3(0.267, 0.005, 0.329);
  const vec3 c1 = vec3(0.282, 0.140, 0.457);
  const vec3 c2 = vec3(0.127, 0.566, 0.550);
  const vec3 c3 = vec3(0.993, 0.906, 0.144);
  if (t < 0.33) return mix(c0, c1, t / 0.33);
  if (t < 0.66) return mix(c1, c2, (t - 0.33) / 0.33);
  return mix(c2, c3, (t - 0.66) / 0.34);
}

vec3 magma(float t) {
  const vec3 c0 = vec3(0.001, 0.000, 0.014);
  const vec3 c1 = vec3(0.316, 0.071, 0.485);
  const vec3 c2 = vec3(0.716, 0.215, 0.475);
  const vec3 c3 = vec3(0.987, 0.645, 0.440);
  const vec3 c4 = vec3(0.987, 0.991, 0.749);
  if (t < 0.25) return mix(c0, c1, t * 4.0);
  if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
  if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
  return mix(c3, c4, (t - 0.75) * 4.0);
}

vec3 inferno(float t) {
  const vec3 c0 = vec3(0.001, 0.000, 0.014);
  const vec3 c1 = vec3(0.341, 0.062, 0.429);
  const vec3 c2 = vec3(0.735, 0.216, 0.330);
  const vec3 c3 = vec3(0.978, 0.557, 0.035);
  const vec3 c4 = vec3(0.988, 0.998, 0.645);
  if (t < 0.25) return mix(c0, c1, t * 4.0);
  if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
  if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
  return mix(c3, c4, (t - 0.75) * 4.0);
}

vec3 plasma(float t) {
  const vec3 c0 = vec3(0.050, 0.030, 0.528);
  const vec3 c1 = vec3(0.494, 0.012, 0.658);
  const vec3 c2 = vec3(0.798, 0.280, 0.470);
  const vec3 c3 = vec3(0.973, 0.580, 0.254);
  const vec3 c4 = vec3(0.940, 0.975, 0.131);
  if (t < 0.25) return mix(c0, c1, t * 4.0);
  if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
  if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
  return mix(c3, c4, (t - 0.75) * 4.0);
}

vec3 oceanMap(float t) {
  const vec3 c0 = vec3(0.025, 0.055, 0.105);
  const vec3 c1 = vec3(0.045, 0.210, 0.365);
  const vec3 c2 = vec3(0.085, 0.530, 0.690);
  const vec3 c3 = vec3(0.220, 0.780, 0.860);
  const vec3 c4 = vec3(0.910, 0.985, 1.000);
  if (t < 0.25) return mix(c0, c1, t * 4.0);
  if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
  if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
  return mix(c3, c4, (t - 0.75) * 4.0);
}

vec3 applyColormap(float t, int id) {
  t = clamp(t, 0.0, 1.0);
  if (id == 0) return viridis(t);
  if (id == 1) return magma(t);
  if (id == 2) return inferno(t);
  if (id == 3) return plasma(t);
  if (id == 4) return oceanMap(t);
  if (id == 5) return vec3(t);
  return vec3(1.0 - t);
}

float hzToMel(float f) {
  return 2595.0 * log(1.0 + max(0.0, f) / 700.0) / 2.302585092994046;
}

float melToHz(float m) {
  return 700.0 * (pow(10.0, m / 2595.0) - 1.0);
}

void main() {
  float fMinN = clamp(u_freqMinNorm, 0.0, 0.999);
  float fMaxN = clamp(u_freqMaxNorm, fMinN + 0.001, 1.0);
  float dispFLo = mix(u_fMin, u_fMax, fMinN);
  float dispFHi = mix(u_fMin, u_fMax, fMaxN);
  float targetF;
  if (u_logFreq == 1 || u_texYScale == 2) {
    float fLo = max(10.0, dispFLo);
    float fHi = max(fLo + 10.0, dispFHi);
    targetF = fLo * pow(fHi / fLo, v_uv.y);
  } else if (u_texYScale == 1) {
    float mLo = hzToMel(dispFLo);
    float mHi = hzToMel(dispFHi);
    targetF = melToHz(mix(mLo, mHi, v_uv.y));
  } else {
    targetF = mix(dispFLo, dispFHi, v_uv.y);
  }

  float yNorm;
  if (u_texYScale == 1) {
    float mMin = hzToMel(u_fMin);
    float mMax = hzToMel(u_fMax);
    yNorm = (hzToMel(targetF) - mMin) / max(1e-3, mMax - mMin);
  } else if (u_texYScale == 2) {
    float fLoT = max(1.0, u_fMin);
    float fHiT = max(fLoT + 1.0, u_fMax);
    yNorm = log(max(fLoT, targetF) / fLoT) / max(1e-4, log(fHiT / fLoT));
  } else {
    yNorm = (targetF - u_fMin) / max(1.0, u_fMax - u_fMin);
  }
  float rowsSafe = max(1.0, u_texRows);
  float y;
  if (u_texYScale == 1) {
    // Slaney triangular Mel filterbank places filter m (0..rows-1) at (m + 1) / (rows + 1)
    y = clamp((clamp(yNorm, 0.0, 1.0) * (rowsSafe + 1.0) - 0.5) / rowsSafe, 0.5 / rowsSafe, (rowsSafe - 0.5) / rowsSafe);
  } else {
    y = (clamp(yNorm, 0.0, 1.0) * (rowsSafe - 1.0) + 0.5) / rowsSafe;
  }

  float ux = v_uv.x * u_uvScale.x + u_uvOffset.x;
  float db;
  float effMinDb = u_minDb;
  float effMaxDb = u_maxDb;
  bool useAlt = (u_hasAltTex == 1) && (u_splitX >= 0.0) && (v_uv.x > u_splitX);
  if (ux < 0.0 || ux > 1.0) {
    if (u_hasUnderlay == 1) {
      float uux = v_uv.x * u_underlayUvScale.x + u_underlayUvOffset.x;
      if (uux < 0.0 || uux > 1.0) {
        outColor = vec4(0.03, 0.045, 0.07, 1.0);
        return;
      }
      db = texture(u_underlayTex, vec2(uux, y)).r;
    } else {
      outColor = vec4(0.03, 0.045, 0.07, 1.0);
      return;
    }
  } else if (useAlt) {
    float aux = v_uv.x * u_altUvScale.x + u_altUvOffset.x;
    if (aux >= 0.0 && aux <= 1.0) {
      db = texture(u_altTex, vec2(aux, y)).r;
      effMinDb = u_altMinDb;
      effMaxDb = u_altMaxDb;
    } else {
      db = texture(u_tex, vec2(ux, y)).r;
    }
  } else {
    db = texture(u_tex, vec2(ux, y)).r;
  }

  float span = max(1.0, effMaxDb - effMinDb);
  float norm = (db - effMinDb) / span;
  norm = (norm - 0.5) * u_contrast + 0.5 + u_brightness;
  vec3 rgb = applyColormap(norm, u_colormap);
  if ((u_hasAltTex == 1) && (u_splitX >= 0.0) && abs(v_uv.x - u_splitX) < 0.0022) {
    rgb = vec3(0.22, 0.74, 0.97);
  }
  outColor = vec4(rgb, 1.0);
}
`;

export function sampleColormapRgb(t: number, cmap: ColormapId): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  const lerp = (a: number[], b: number[], u: number): [number, number, number] => [
    Math.round((a[0] + (b[0] - a[0]) * u) * 255),
    Math.round((a[1] + (b[1] - a[1]) * u) * 255),
    Math.round((a[2] + (b[2] - a[2]) * u) * 255),
  ];
  const stops: Record<ColormapId, number[][]> = {
    viridis: [
      [0.267, 0.005, 0.329],
      [0.282, 0.14, 0.457],
      [0.127, 0.566, 0.55],
      [0.993, 0.906, 0.144],
    ],
    magma: [
      [0.001, 0.0, 0.014],
      [0.316, 0.071, 0.485],
      [0.716, 0.215, 0.475],
      [0.987, 0.645, 0.44],
      [0.987, 0.991, 0.749],
    ],
    inferno: [
      [0.001, 0.0, 0.014],
      [0.341, 0.062, 0.429],
      [0.735, 0.216, 0.33],
      [0.978, 0.557, 0.035],
      [0.988, 0.998, 0.645],
    ],
    plasma: [
      [0.05, 0.03, 0.528],
      [0.494, 0.012, 0.658],
      [0.798, 0.28, 0.47],
      [0.973, 0.58, 0.254],
      [0.94, 0.975, 0.131],
    ],
    ocean: [
      [0.025, 0.055, 0.105],
      [0.045, 0.21, 0.365],
      [0.085, 0.53, 0.69],
      [0.22, 0.78, 0.86],
      [0.91, 0.985, 1.0],
    ],
    grayscale: [
      [0, 0, 0],
      [1, 1, 1],
    ],
    inverted_gray: [
      [1, 1, 1],
      [0, 0, 0],
    ],
  };
  const pal = stops[cmap];
  const scaled = x * (pal.length - 1);
  const idx = Math.min(pal.length - 2, Math.floor(scaled));
  return lerp(pal[idx], pal[idx + 1], scaled - idx);
}

export interface SpectrogramRenderUniforms {
  minDb: number;
  maxDb: number;
  brightness: number;
  contrast: number;
  colormap: ColormapId;
  logFreq: boolean;
  /** Vertical row spacing of the primary texture (`linear` STFT/PCEN/LTSA, `mel` Mel-64, `log` Morlet CWT). */
  texYScale?: 'linear' | 'mel' | 'log';
  uvOffset?: [number, number];
  uvScale?: [number, number];
  underlayUvOffset?: [number, number];
  underlayUvScale?: [number, number];
  altUvOffset?: [number, number];
  altUvScale?: [number, number];
  freqMinNorm?: number;
  freqMaxNorm?: number;
  /** Normalized `[0..1]` horizontal split curtain position (disabled when `< 0` or omitted). */
  splitX?: number;
  /** Optional independent dB range for the Split Curtain alternate tile (`4-Stage WMD` / `PCEN`). */
  altMinDb?: number;
  altMaxDb?: number;
}

/**
 * Compute exact 5th & 99.5th percentile dB range over the visible time & frequency window of a tile.
 * Clamped cleanly so maxDb >= minDb + 15.
 */
export function computeAutoDbRange(
  tile: SpectrogramTile,
  freqMinNorm = 0,
  freqMaxNorm = 1,
  tMinNorm = 0,
  tMaxNorm = 1,
): { minDb: number; maxDb: number } {
  if (!tile || tile.rows === 0 || tile.cols === 0 || tile.data.length === 0) {
    return { minDb: -92, maxDb: -22 };
  }
  const fMinN = Math.max(0, Math.min(0.999, freqMinNorm));
  const fMaxN = Math.max(fMinN + 0.001, Math.min(1, freqMaxNorm));
  const tMinN = Math.max(0, Math.min(0.999, tMinNorm));
  const tMaxN = Math.max(tMinN + 0.001, Math.min(1, tMaxNorm));
  const r0 = Math.max(0, Math.min(tile.rows - 1, Math.floor(fMinN * (tile.rows - 1))));
  const r1 = Math.max(r0, Math.min(tile.rows - 1, Math.ceil(fMaxN * (tile.rows - 1))));
  const c0 = Math.max(0, Math.min(tile.cols - 1, Math.floor(tMinN * (tile.cols - 1))));
  const c1 = Math.max(c0, Math.min(tile.cols - 1, Math.ceil(tMaxN * (tile.cols - 1))));
  const visibleCount = (r1 - r0 + 1) * (c1 - c0 + 1);
  const buf = new Float32Array(visibleCount);
  let count = 0;
  for (let r = r0; r <= r1; r++) {
    const rowOff = r * tile.cols;
    for (let c = c0; c <= c1; c++) {
      const v = tile.data[rowOff + c];
      if (Number.isFinite(v) && v > -220) {
        buf[count++] = v;
      }
    }
  }
  if (count < 4) {
    return { minDb: -92, maxDb: -22 };
  }
  const valid = buf.subarray(0, count);
  valid.sort();
  const p05Idx = Math.max(0, Math.min(count - 1, Math.floor(0.05 * (count - 1))));
  const p995Idx = Math.max(p05Idx, Math.min(count - 1, Math.floor(0.995 * (count - 1))));
  const rawMin = Math.round(valid[p05Idx]);
  const rawMax = Math.round(valid[p995Idx]);
  const minDb = Math.max(-140, Math.min(145, rawMin));
  const maxDb = Math.max(minDb + 15, Math.min(160, rawMax));
  return { minDb, maxDb };
}

interface SonicletPerfCounters {
  tileIpcCount: number;
  texUploadCount: number;
  renderCount: number;
}

function getSonicletPerf(): SonicletPerfCounters | null {
  if (typeof window === 'undefined') return null;
  const w = window as unknown as { __sonicletPerf?: SonicletPerfCounters };
  if (!w.__sonicletPerf) {
    w.__sonicletPerf = { tileIpcCount: 0, texUploadCount: 0, renderCount: 0 };
  }
  return w.__sonicletPerf;
}

interface CachedUniformLocations {
  u_tex: WebGLUniformLocation | null;
  u_underlayTex: WebGLUniformLocation | null;
  u_altTex: WebGLUniformLocation | null;
  u_hasUnderlay: WebGLUniformLocation | null;
  u_hasAltTex: WebGLUniformLocation | null;
  u_splitX: WebGLUniformLocation | null;
  u_minDb: WebGLUniformLocation | null;
  u_maxDb: WebGLUniformLocation | null;
  u_altMinDb: WebGLUniformLocation | null;
  u_altMaxDb: WebGLUniformLocation | null;
  u_brightness: WebGLUniformLocation | null;
  u_contrast: WebGLUniformLocation | null;
  u_colormap: WebGLUniformLocation | null;
  u_logFreq: WebGLUniformLocation | null;
  u_texYScale: WebGLUniformLocation | null;
  u_texRows: WebGLUniformLocation | null;
  u_fMin: WebGLUniformLocation | null;
  u_fMax: WebGLUniformLocation | null;
  u_freqMinNorm: WebGLUniformLocation | null;
  u_freqMaxNorm: WebGLUniformLocation | null;
  u_uvOffset: WebGLUniformLocation | null;
  u_uvScale: WebGLUniformLocation | null;
  u_underlayUvOffset: WebGLUniformLocation | null;
  u_underlayUvScale: WebGLUniformLocation | null;
  u_altUvOffset: WebGLUniformLocation | null;
  u_altUvScale: WebGLUniformLocation | null;
}

export class SpectrogramWebGL {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext | null = null;
  private program: WebGLProgram | null = null;
  private uniformsLoc: CachedUniformLocations | null = null;
  private texture: WebGLTexture | null = null;
  private underlayTexture: WebGLTexture | null = null;
  private altTexture: WebGLTexture | null = null;
  private vao: WebGLVertexArrayObject | null = null;
  private tile: SpectrogramTile | null = null;
  private lastUploadedTile: SpectrogramTile | null = null;
  private underlayTile: SpectrogramTile | null = null;
  private lastUploadedUnderlay: SpectrogramTile | null = null;
  private altTile: SpectrogramTile | null = null;
  private lastUploadedAlt: SpectrogramTile | null = null;
  private hasFloatLinear = false;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.initGL();
  }

  private initGL(): void {
    const gl = this.canvas.getContext('webgl2', {
      antialias: false,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    if (!gl) return;
    this.gl = gl;

    // MANDATORY GUARDRAIL 2: Check OES_texture_float_linear before using LINEAR on R32F
    const ext = gl.getExtension('OES_texture_float_linear');
    this.hasFloatLinear = Boolean(ext);

    const vs = this.compile(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = this.compile(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    if (!vs || !fs) return;

    const prog = gl.createProgram();
    if (!prog) return;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      gl.deleteProgram(prog);
      return;
    }
    this.program = prog;
    this.uniformsLoc = {
      u_tex: gl.getUniformLocation(prog, 'u_tex'),
      u_underlayTex: gl.getUniformLocation(prog, 'u_underlayTex'),
      u_altTex: gl.getUniformLocation(prog, 'u_altTex'),
      u_hasUnderlay: gl.getUniformLocation(prog, 'u_hasUnderlay'),
      u_hasAltTex: gl.getUniformLocation(prog, 'u_hasAltTex'),
      u_splitX: gl.getUniformLocation(prog, 'u_splitX'),
      u_minDb: gl.getUniformLocation(prog, 'u_minDb'),
      u_maxDb: gl.getUniformLocation(prog, 'u_maxDb'),
      u_altMinDb: gl.getUniformLocation(prog, 'u_altMinDb'),
      u_altMaxDb: gl.getUniformLocation(prog, 'u_altMaxDb'),
      u_brightness: gl.getUniformLocation(prog, 'u_brightness'),
      u_contrast: gl.getUniformLocation(prog, 'u_contrast'),
      u_colormap: gl.getUniformLocation(prog, 'u_colormap'),
      u_logFreq: gl.getUniformLocation(prog, 'u_logFreq'),
      u_texYScale: gl.getUniformLocation(prog, 'u_texYScale'),
      u_texRows: gl.getUniformLocation(prog, 'u_texRows'),
      u_fMin: gl.getUniformLocation(prog, 'u_fMin'),
      u_fMax: gl.getUniformLocation(prog, 'u_fMax'),
      u_freqMinNorm: gl.getUniformLocation(prog, 'u_freqMinNorm'),
      u_freqMaxNorm: gl.getUniformLocation(prog, 'u_freqMaxNorm'),
      u_uvOffset: gl.getUniformLocation(prog, 'u_uvOffset'),
      u_uvScale: gl.getUniformLocation(prog, 'u_uvScale'),
      u_underlayUvOffset: gl.getUniformLocation(prog, 'u_underlayUvOffset'),
      u_underlayUvScale: gl.getUniformLocation(prog, 'u_underlayUvScale'),
      u_altUvOffset: gl.getUniformLocation(prog, 'u_altUvOffset'),
      u_altUvScale: gl.getUniformLocation(prog, 'u_altUvScale'),
    };

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, 'a_pos');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    this.vao = vao;

    const filterMode = this.hasFloatLinear ? gl.LINEAR : gl.NEAREST;

    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filterMode);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filterMode);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.texture = tex;

    const uTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, uTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filterMode);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filterMode);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.underlayTexture = uTex;

    const aTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, aTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filterMode);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filterMode);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.altTexture = aTex;
  }

  private compile(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader | null {
    const sh = gl.createShader(type);
    if (!sh) return null;
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      gl.deleteShader(sh);
      return null;
    }
    return sh;
  }

  public uploadTile(tile: SpectrogramTile): void {
    if (this.lastUploadedTile === tile) return;
    this.tile = tile;
    this.lastUploadedTile = tile;
    if (!this.gl || !this.texture) return;
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, tile.cols, tile.rows, 0, gl.RED, gl.FLOAT, tile.data);
    const perf = getSonicletPerf();
    if (perf) perf.texUploadCount++;
  }

  public uploadUnderlayTile(tile: SpectrogramTile | null): void {
    if (this.lastUploadedUnderlay === tile) return;
    this.underlayTile = tile;
    this.lastUploadedUnderlay = tile;
    if (!tile || !this.gl || !this.underlayTexture) return;
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.underlayTexture);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, tile.cols, tile.rows, 0, gl.RED, gl.FLOAT, tile.data);
  }

  public uploadAltTile(tile: SpectrogramTile | null): void {
    if (this.lastUploadedAlt === tile) return;
    this.altTile = tile;
    this.lastUploadedAlt = tile;
    if (!tile || !this.gl || !this.altTexture) return;
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.altTexture);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, tile.cols, tile.rows, 0, gl.RED, gl.FLOAT, tile.data);
    const perf = getSonicletPerf();
    if (perf) perf.texUploadCount++;
  }

  public render(uniforms: SpectrogramRenderUniforms): void {
    if (!this.tile) return;
    const perf = getSonicletPerf();
    if (perf) perf.renderCount++;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    const uvOffset = uniforms.uvOffset ?? [0, 0];
    const uvScale = uniforms.uvScale ?? [1, 1];
    const underlayUvOffset = uniforms.underlayUvOffset ?? [0, 0];
    const underlayUvScale = uniforms.underlayUvScale ?? [1, 1];
    const altUvOffset = uniforms.altUvOffset ?? uvOffset;
    const altUvScale = uniforms.altUvScale ?? uvScale;
    const freqMinNorm = Math.max(0, Math.min(0.999, uniforms.freqMinNorm ?? 0));
    const freqMaxNorm = Math.max(freqMinNorm + 0.001, Math.min(1, uniforms.freqMaxNorm ?? 1));

    if (this.gl && this.program && this.uniformsLoc && this.texture && this.vao) {
      const gl = this.gl;
      const loc = this.uniformsLoc;
      gl.viewport(0, 0, w, h);
      gl.useProgram(this.program);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.texture);
      gl.uniform1i(loc.u_tex, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.underlayTexture ?? this.texture);
      gl.uniform1i(loc.u_underlayTex, 1);
      gl.uniform1i(loc.u_hasUnderlay, this.underlayTile && this.underlayTexture ? 1 : 0);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.altTexture ?? this.texture);
      gl.uniform1i(loc.u_altTex, 2);
      const hasAlt = Boolean(this.altTile && this.altTexture && uniforms.splitX !== undefined && uniforms.splitX >= 0);
      gl.uniform1i(loc.u_hasAltTex, hasAlt ? 1 : 0);
      gl.uniform1f(loc.u_splitX, hasAlt ? (uniforms.splitX ?? -1) : -1);

      gl.uniform1f(loc.u_minDb, uniforms.minDb);
      gl.uniform1f(loc.u_maxDb, uniforms.maxDb);
      gl.uniform1f(loc.u_altMinDb, uniforms.altMinDb ?? uniforms.minDb);
      gl.uniform1f(loc.u_altMaxDb, uniforms.altMaxDb ?? uniforms.maxDb);
      gl.uniform1f(loc.u_brightness, uniforms.brightness);
      gl.uniform1f(loc.u_contrast, uniforms.contrast);
      gl.uniform1i(loc.u_colormap, COLORMAP_INDEX[uniforms.colormap]);
      gl.uniform1i(loc.u_logFreq, uniforms.logFreq ? 1 : 0);
      const texYScaleInt =
        uniforms.texYScale === 'mel' ? 1 : uniforms.texYScale === 'log' ? 2 : 0;
      gl.uniform1i(loc.u_texYScale, texYScaleInt);
      gl.uniform1f(loc.u_texRows, Math.max(1, this.tile.rows));
      gl.uniform1f(loc.u_fMin, this.tile.fMin);
      gl.uniform1f(loc.u_fMax, this.tile.fMax);
      gl.uniform1f(loc.u_freqMinNorm, freqMinNorm);
      gl.uniform1f(loc.u_freqMaxNorm, freqMaxNorm);
      gl.uniform2f(loc.u_uvOffset, uvOffset[0], uvOffset[1]);
      gl.uniform2f(loc.u_uvScale, uvScale[0], uvScale[1]);
      gl.uniform2f(loc.u_underlayUvOffset, underlayUvOffset[0], underlayUvOffset[1]);
      gl.uniform2f(loc.u_underlayUvScale, underlayUvScale[0], underlayUvScale[1]);
      gl.uniform2f(loc.u_altUvOffset, altUvOffset[0], altUvOffset[1]);
      gl.uniform2f(loc.u_altUvScale, altUvScale[0], altUvScale[1]);
      gl.bindVertexArray(this.vao);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.bindVertexArray(null);
      return;
    }

    // 2D Canvas graceful fallback if WebGL2 unavailable
    const ctx2d = this.canvas.getContext('2d');
    if (!ctx2d) return;
    const { cols, rows, data } = this.tile;
    const r0 = Math.max(0, Math.min(rows - 1, Math.floor(freqMinNorm * (rows - 1))));
    const r1 = Math.max(r0, Math.min(rows - 1, Math.ceil(freqMaxNorm * (rows - 1))));
    const visRows = Math.max(1, r1 - r0 + 1);
    const img = ctx2d.createImageData(cols, visRows);
    const span = Math.max(1, uniforms.maxDb - uniforms.minDb);
    for (let i = 0; i < visRows; i++) {
      const r = r0 + i;
      const dstRow = visRows - 1 - i;
      for (let c = 0; c < cols; c++) {
        let norm = (data[r * cols + c] - uniforms.minDb) / span;
        norm = (norm - 0.5) * uniforms.contrast + 0.5 + uniforms.brightness;
        const [R, G, B] = sampleColormapRgb(norm, uniforms.colormap);
        const off = (dstRow * cols + c) * 4;
        img.data[off] = R;
        img.data[off + 1] = G;
        img.data[off + 2] = B;
        img.data[off + 3] = 255;
      }
    }
    const tmp = document.createElement('canvas');
    tmp.width = cols;
    tmp.height = visRows;
    tmp.getContext('2d')?.putImageData(img, 0, 0);
    ctx2d.imageSmoothingEnabled = true;
    ctx2d.drawImage(tmp, 0, 0, w, h);
  }

  public dispose(): void {
    if (!this.gl) return;
    if (this.texture) this.gl.deleteTexture(this.texture);
    if (this.underlayTexture) this.gl.deleteTexture(this.underlayTexture);
    if (this.altTexture) this.gl.deleteTexture(this.altTexture);
    if (this.program) this.gl.deleteProgram(this.program);
    if (this.vao) this.gl.deleteVertexArray(this.vao);
    this.gl = null;
  }
}

/** 1-Click 300-DPI Publication Figure Export (PNG or Vector SVG) */
export function exportPublicationFigure(
  sourceCanvas: HTMLCanvasElement,
  tile: SpectrogramTile,
  uniforms: SpectrogramRenderUniforms,
  title: string,
  format: 'png' | 'svg',
  bounds?: {
    viewStartSec?: number;
    viewEndSec?: number;
    freqMinHz?: number;
    freqMaxHz?: number;
  },
): void {
  const tStart = bounds?.viewStartSec ?? tile.tStart;
  const tEnd = bounds?.viewEndSec ?? tile.tEnd;
  const fMin = bounds?.freqMinHz ?? tile.fMin;
  const fMax = bounds?.freqMaxHz ?? tile.fMax;
  const dataUrl = sourceCanvas.toDataURL('image/png');
  if (format === 'png') {
    const out = document.createElement('canvas');
    out.width = 2400;
    out.height = 1350;
    const ctx = out.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, out.width, out.height);
    ctx.fillStyle = '#0F172A';
    ctx.font = 'bold 34px Inter, sans-serif';
    ctx.fillText(`Soniclet v1.0.0 — ${title}`, 140, 74);
    ctx.font = '22px JetBrains Mono, monospace';
    ctx.fillStyle = '#475569';
    ctx.fillText(
      `Time: ${tStart.toFixed(2)}–${tEnd.toFixed(2)} s | Freq: ${(fMin / 1000).toFixed(2)}–${(fMax / 1000).toFixed(2)} kHz | Range: ${uniforms.minDb.toFixed(0)}..${uniforms.maxDb.toFixed(0)} dB`,
      140,
      114,
    );
    ctx.drawImage(sourceCanvas, 140, 145, 2040, 1060);
    ctx.strokeStyle = '#0F172A';
    ctx.lineWidth = 2;
    ctx.strokeRect(140, 145, 2040, 1060);

    // Colorbar
    for (let y = 0; y < 1060; y++) {
      const t = 1 - y / 1059;
      const [r, g, b] = sampleColormapRgb(t, uniforms.colormap);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(2210, 145 + y, 36, 2);
    }
    ctx.strokeRect(2210, 145, 36, 1060);
    ctx.fillStyle = '#0F172A';
    ctx.font = '22px JetBrains Mono, monospace';
    ctx.fillText(`${uniforms.maxDb.toFixed(0)} dB`, 2258, 165);
    ctx.fillText(`${uniforms.minDb.toFixed(0)} dB`, 2258, 1205);

    const a = document.createElement('a');
    a.href = out.toDataURL('image/png');
    a.download = `soniclet_figure_300dpi_${Date.now()}.png`;
    a.click();
    return;
  }

  const svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="675" viewBox="0 0 1200 675">
  <rect width="1200" height="675" fill="#ffffff"/>
  <text x="72" y="38" font-family="Inter, sans-serif" font-size="17" font-weight="600" fill="#0f172a">Soniclet v1.0.0 — ${title.replace(/&/g, '&amp;')}</text>
  <text x="72" y="58" font-family="JetBrains Mono, monospace" font-size="11" fill="#475569">Time ${tStart.toFixed(2)}–${tEnd.toFixed(2)} s · Freq ${(fMin / 1000).toFixed(2)}–${(fMax / 1000).toFixed(2)} kHz · ${uniforms.minDb.toFixed(0)}..${uniforms.maxDb.toFixed(0)} dB</text>
  <image href="${dataUrl}" x="72" y="72" width="1020" height="530" preserveAspectRatio="none"/>
  <rect x="72" y="72" width="1020" height="530" fill="none" stroke="#0f172a" stroke-width="1.2"/>
  <text x="582" y="638" text-anchor="middle" font-family="Inter, sans-serif" font-size="13" fill="#0f172a">Time (s)</text>
  <text x="24" y="337" text-anchor="middle" transform="rotate(-90 24 337)" font-family="Inter, sans-serif" font-size="13" fill="#0f172a">Frequency (kHz)</text>
</svg>`;
  const blob = new Blob([svg], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `soniclet_publication_figure_${Date.now()}.svg`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
