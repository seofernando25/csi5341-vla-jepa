import { m4, v3 } from './math.js';
import { Post } from './post.js';

const VS = `#version 300 es
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNrm; layout(location=2) in vec2 aUV;
layout(location=3) in vec4 iM0; layout(location=4) in vec4 iM1; layout(location=5) in vec4 iM2; layout(location=6) in vec4 iM3;
layout(location=7) in vec4 iCol;
uniform mat4 uVP, uLVP; uniform vec4 uUV;
out vec3 vW; out vec3 vN; out vec2 vUV; out vec4 vCol; out vec4 vL;
void main(){
  mat4 M = mat4(iM0, iM1, iM2, iM3);
  vec4 w = M * vec4(aPos, 1.0);
  vW = w.xyz; mat3 m3 = mat3(M); mat3 cof = mat3(cross(m3[1], m3[2]), cross(m3[2], m3[0]), cross(m3[0], m3[1])); vN = normalize(cof * aNrm);
  vUV = aUV * uUV.zw + uUV.xy; vCol = iCol; vL = uLVP * w;
  gl_Position = uVP * w;
}`;

const FS = `#version 300 es
precision highp float; precision highp sampler2DShadow;
in vec3 vW; in vec3 vN; in vec2 vUV; in vec4 vCol; in vec4 vL;
uniform sampler2D uTex; uniform sampler2DShadow uSh;
uniform int uMode; uniform vec3 uMat; uniform float uHDR; uniform vec3 uSun, uSunCol, uSky, uGround, uEye, uBg; uniform float uFog;
out vec4 o;
float h(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float n2(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h(i), h(i + vec2(1, 0)), f.x), mix(h(i + vec2(0, 1)), h(i + vec2(1, 1)), f.x), f.y); }
void main(){
  vec4 c = vCol;
  if (uMode >= 1 && uMode <= 3) { vec4 t = texture(uTex, vUV); c = (uMode == 2) ? vec4(t.rgb * vCol.rgb, t.a * vCol.a) : vec4(t.rgb * vCol.rgb, vCol.a); }
  if (c.a < 0.02) discard;
  vec3 base = pow(c.rgb, vec3(2.2));
  if (uMode != 3 && uMode != 4 && uMat.x < 0.95) {
    float g = n2(vW.xz * 90.0 + vW.y * 70.0) * 0.5 + n2(vW.xy * 260.0) * 0.5;
    base *= 0.9 + 0.2 * g;
  }
  vec3 N = normalize(vN); if (!gl_FrontFacing) N = -N;
  vec3 lit;
  if (uMode == 3) lit = base * 1.15;
  else if (uMode == 4) {
    vec3 V = normalize(uEye - vW), L = uSun, H = normalize(L + V);
    float NL = max(dot(N, L), 0.0), NH = max(dot(N, H), 0.0), NV = max(dot(N, V), 0.001), VH = max(dot(V, H), 0.0);
    float fres = pow(1.0 - NV, 4.0);
    float edge = pow(1.0 - NV, 2.0);
    if (!gl_FrontFacing) {
      lit = base * (0.28 + 0.25 * uMat.z);
      c.a *= 0.26;
    } else {
      float rough = clamp(uMat.x, 0.035, 0.35), a = rough * rough, a2 = a * a;
      float dd = NH * NH * (a2 - 1.0) + 1.0, D = a2 / (3.14159 * dd * dd);
      float k = (rough + 1.0) * (rough + 1.0) / 8.0, Vis = 0.25 / ((NL * (1.0 - k) + k) * (NV * (1.0 - k) + k) + 1e-4);
      float F = 0.045 + 0.955 * pow(1.0 - VH, 5.0);
      // Crisp curved studio softbox window reflection along the glossy gelatin dome & barrel
      vec3 L2 = normalize(vec3(0.28, 0.88, 0.38)), H2 = normalize(L2 + V);
      float NH2 = max(dot(N, H2), 0.0);
      float strip = smoothstep(0.986, 0.9985, NH2) * 1.15 + pow(NH2, 84.0) * 0.24;
      // Second subtle cool rim reflection on the opposite side
      vec3 L3 = normalize(vec3(-0.65, 0.55, -0.52)), H3 = normalize(L3 + V);
      float rimSpec = pow(max(dot(N, H3), 0.0), 32.0) * 0.42;
      float alpha = clamp(mix(c.a * 0.38, 0.96, edge), 0.16, 0.96);
      // Beer-Lambert optical depth: jewel-clear center, deep rich dark-saturated gelatin rim
      vec3 body = mix(base * 1.15, base * 0.14, edge * 0.88);
      vec3 spec = min(vec3(3.8), uSunCol * NL * D * Vis * F * 1.6 + vec3(1.0, 0.99, 0.97) * strip + uSky * rimSpec);
      vec3 rim = mix(base * 0.6, vec3(0.95, 0.98, 1.0), 0.55) * fres * 0.65;
      lit = body * (0.35 + 0.70 * NL + uMat.z * (0.55 + 0.45 * (1.0 - edge))) + (spec + rim) / max(alpha, 0.26);
      c.a = alpha;
    }
  } else {
    vec3 p = vL.xyz / vL.w * 0.5 + 0.5; float sh = 1.0;
    if (p.x > 0.0 && p.x < 1.0 && p.y > 0.0 && p.y < 1.0 && p.z < 1.0) {
      sh = 0.0; vec2 e = vec2(1.0 / 2048.0);
      for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) sh += texture(uSh, vec3(p.xy + vec2(i, j) * e, p.z - 0.0015));
      sh /= 9.0;
    }
    float rough = clamp(uMat.x, 0.05, 1.0), metal = uMat.y;
    vec3 V = normalize(uEye - vW), L = uSun, H = normalize(L + V);
    float NL = max(dot(N, L), 0.0), NH = max(dot(N, H), 0.0), NV = max(dot(N, V), 0.001), VH = max(dot(V, H), 0.0);
    float a = rough * rough, a2 = a * a, dd = NH * NH * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159 * dd * dd);
    float k = (rough + 1.0) * (rough + 1.0) / 8.0, Vis = 0.25 / ((NL * (1.0 - k) + k) * (NV * (1.0 - k) + k) + 1e-4);
    vec3 F0 = mix(vec3(0.04), base, metal), F = F0 + (1.0 - F0) * pow(1.0 - VH, 5.0);
    vec3 diff = base * (1.0 - metal);
    vec3 amb = mix(uGround, uSky, N.y * 0.5 + 0.5);
    vec3 R = reflect(-V, N); vec3 env = mix(uGround, uSky * 1.4, clamp(R.y * 0.5 + 0.5, 0.0, 1.0));
    vec3 Fe = F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(1.0 - NV, 5.0);
    lit = diff * (amb + uSunCol * NL * sh * 0.95) + uSunCol * sh * NL * D * Vis * F * 0.8 + env * Fe * (1.0 - rough * 0.8) * (0.35 + 0.65 * metal);
    if (uMode == 1 && rough >= 0.95) {
      float fuzz = pow(1.0 - NV, 2.3) * (0.45 + 0.55 * NL * sh);
      lit += base * vec3(0.62, 0.80, 0.66) * fuzz * 0.52;
    }
    lit += base * uMat.z;
  }
  float fog = clamp((length(vW - uEye) - 4.0) * uFog, 0.0, 0.85);
  lit = mix(lit, pow(uBg, vec3(2.2)), fog);
  o = uHDR > 0.5 ? vec4(lit, c.a) : vec4(pow(lit, vec3(1.0 / 2.2)), c.a);
}`;

const SH_VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=3) in vec4 iM0; layout(location=4) in vec4 iM1; layout(location=5) in vec4 iM2; layout(location=6) in vec4 iM3;
uniform mat4 uVP;
void main(){ gl_Position = uVP * (mat4(iM0, iM1, iM2, iM3) * vec4(aPos, 1.0)); }`;

const SH_FS = `#version 300 es
precision mediump float;
void main(){}`;

const SHADOW = 2048;

export class Renderer {
  constructor(canvas) {
    const gl = this.gl = canvas.getContext('webgl2', { antialias: true, alpha: false });
    if (!gl) throw new Error('WebGL2 is not available');
    this.canvas = canvas;
    this.prog = this.program(VS, FS);
    this.shProg = this.program(SH_VS, SH_FS);
    this.shVP = gl.getUniformLocation(this.shProg, 'uVP');
    this.u = {};
    for (const n of ['uVP', 'uLVP', 'uUV', 'uTex', 'uSh', 'uMode', 'uMat', 'uHDR', 'uSun', 'uSunCol', 'uSky', 'uGround', 'uEye', 'uBg', 'uFog']) this.u[n] = gl.getUniformLocation(this.prog, n);
    gl.useProgram(this.prog);
    gl.uniform1i(this.u.uTex, 0); gl.uniform1i(this.u.uSh, 1);
    this.ibuf = gl.createBuffer();
    this._ibufCap = 64;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.ibuf);
    gl.bufferData(gl.ARRAY_BUFFER, this._ibufCap * 80, gl.DYNAMIC_DRAW);
    this.tmp = new Float32Array(20);
    this.white = this.texFrom(Object.assign(document.createElement('canvas'), { width: 1, height: 1 }), true);
    this.shTex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, this.shTex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, SHADOW, SHADOW);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE], [gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    this.shFb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, this.shFb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shTex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    try { this.post = new Post(this); } catch (e) { console.warn('post disabled', e); this.post = null; }
    this.aniso = gl.getExtension('EXT_texture_filter_anisotropic');
  }

  program(vs, fs) {
    const gl = this.gl, p = gl.createProgram();
    for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      gl.attachShader(p, sh);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }

  upload(g) { // geometry -> VAO, cached on the geometry object
    if (g._gl) return g._gl;
    const gl = this.gl, vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    [[g.pos, 0, 3], [g.nrm, 1, 3], [g.uv, 2, 2]].forEach(([a, loc, n]) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(a), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, n, gl.FLOAT, false, 0, 0);
    });
    gl.bindBuffer(gl.ARRAY_BUFFER, this.ibuf);
    for (let i = 0; i < 4; i++) { gl.enableVertexAttribArray(3 + i); gl.vertexAttribPointer(3 + i, 4, gl.FLOAT, false, 80, i * 16); gl.vertexAttribDivisor(3 + i, 1); }
    gl.enableVertexAttribArray(7); gl.vertexAttribPointer(7, 4, gl.FLOAT, false, 80, 64); gl.vertexAttribDivisor(7, 1);
    const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(g.idx), gl.STATIC_DRAW);
    return (g._gl = { vao, n: g.idx.length });
  }

  texFrom(canvas, nomip = false) { // canvas -> texture; set canvas._dirty to re-upload; canvas._dynamic skips mipmaps & uses texSubImage2D
    const gl = this.gl, dyn = nomip || !!canvas._dynamic;
    const first = !canvas._tex;
    if (first) canvas._tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, canvas._tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    if (first || !dyn || canvas._tw !== canvas.width || canvas._th !== canvas.height) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
      canvas._tw = canvas.width; canvas._th = canvas.height;
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, dyn ? gl.LINEAR : gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      if (!dyn && this.aniso) gl.texParameterf(gl.TEXTURE_2D, this.aniso.TEXTURE_MAX_ANISOTROPY_EXT, 8);
    } else {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
    }
    if (!dyn) gl.generateMipmap(gl.TEXTURE_2D);
    canvas._dirty = false;
    return canvas._tex;
  }

  resize() {
    const dpr = Math.min(devicePixelRatio || 1, 1.75), w = Math.round(this.canvas.clientWidth * dpr), h = Math.round(this.canvas.clientHeight * dpr);
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
  }

  draw(node, shadowPass) {
    const w = node.world;
    const sx = w[0] * w[0] + w[1] * w[1] + w[2] * w[2], sy = w[4] * w[4] + w[5] * w[5] + w[6] * w[6], sz = w[8] * w[8] + w[9] * w[9] + w[10] * w[10];
    if (sx < 1e-12 || sy < 1e-12 || sz < 1e-12) return;
    const gl = this.gl, g = this.upload(node.mesh);
    let data, count;
    if (node.inst) {
      count = node.inst.count; if (!count) return;
      const isId = w[0] === 1 && w[5] === 1 && w[10] === 1 && w[15] === 1 && w[12] === 0 && w[13] === 0 && w[14] === 0 && w[1] === 0 && w[2] === 0 && w[4] === 0 && w[6] === 0 && w[8] === 0 && w[9] === 0;
      if (isId) data = node.inst.data;
      else {
        if (!this._instTmp || this._instTmp.length < count * 20) this._instTmp = new Float32Array(count * 20);
        const src = node.inst.data, dst = this._instTmp, m = this._mTmp || (this._mTmp = new Float32Array(16));
        for (let i = 0; i < count; i++) {
          const o = i * 20;
          m4.mul(w, src.subarray(o, o + 16), m);
          dst.set(m, o);
          dst[o + 16] = src[o + 16]; dst[o + 17] = src[o + 17]; dst[o + 18] = src[o + 18]; dst[o + 19] = src[o + 19];
        }
        data = dst;
      }
    } else { data = this.tmp; data.set(w, 0); data.set(node.color, 16); count = 1; }
    if (!shadowPass) {
      const t = node.tex;
      gl.activeTexture(gl.TEXTURE0);
      if (t) { if (!t._tex || t._dirty) this.texFrom(t); gl.bindTexture(gl.TEXTURE_2D, t._tex); } else gl.bindTexture(gl.TEXTURE_2D, this.white);
      gl.uniform1i(this.u.uMode, node.mode); gl.uniform3fv(this.u.uMat, node.mat); gl.uniform4fv(this.u.uUV, node.uv);
    }
    gl.bindVertexArray(g.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.ibuf);
    if (count > this._ibufCap) {
      this._ibufCap = Math.max(count, this._ibufCap * 2);
      gl.bufferData(gl.ARRAY_BUFFER, this._ibufCap * 80, gl.DYNAMIC_DRAW);
    }
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, data.subarray(0, count * 20));
    gl.drawElementsInstanced(gl.TRIANGLES, g.n, gl.UNSIGNED_INT, 0, count);
  }

  // Pre-upload every mesh VAO and static canvas texture once at startup to eliminate mid-talk beat-transition hitches.
  warmup(scene) {
    const walk = (n) => {
      if (n.mesh) this.upload(n.mesh);
      if (n.tex && !n.tex._tex) this.texFrom(n.tex);
      for (let i = 0; i < n.kids.length; i++) walk(n.kids[i]);
    };
    walk(scene.root);
    this.gl.finish();
  }

  // scene: {root, sun:[x,y,z], sunCol, sky, ground, bg, fog, shadowCenter, shadowRadius}; cam: {eye, target, fov}
  render(scene, cam) {
    const gl = this.gl; this.resize();
    scene.root.update(null);
    const items = this._items || (this._items = []); items.length = 0;
    scene.root.collect(items);
    const solid = this._solid || (this._solid = []), sprites = this._spr || (this._spr = []), overlays = this._ov || (this._ov = []);
    solid.length = sprites.length = overlays.length = 0;
    for (let i = 0; i < items.length; i++) {
      const n = items[i];
      if (n._ov) overlays.push(n);
      else if (n.mode !== 2 && n.mode !== 4 && n.color[3] >= 1) solid.push(n);
      else sprites.push(n);
    }
    const sun = v3.norm(scene.sun || [-0.4, 0.9, 0.5]), c0 = scene.shadowCenter || [0, 0, 0], r = scene.shadowRadius || 1.6;
    // Snap shadow frustum center to shadow-map texels so moving shadows never crawl/shimmer.
    const texel = (2 * r) / SHADOW, lv0 = m4.lookAt(v3.add(c0, v3.mul(sun, 6)), c0, [0, 0, -1]);
    const sx = lv0[0] * c0[0] + lv0[4] * c0[1] + lv0[8] * c0[2], sy = lv0[1] * c0[0] + lv0[5] * c0[1] + lv0[9] * c0[2];
    const ox = Math.round(sx / texel) * texel - sx, oy = Math.round(sy / texel) * texel - sy;
    const c = [c0[0] + lv0[0] * ox + lv0[1] * oy, c0[1] + lv0[4] * ox + lv0[5] * oy, c0[2] + lv0[8] * ox + lv0[9] * oy];
    const lvp = m4.mul(m4.ortho(r, r, -12, 12), m4.lookAt(v3.add(c, v3.mul(sun, 6)), c, [0, 0, -1]));
    gl.useProgram(this.shProg);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shFb);
    gl.viewport(0, 0, SHADOW, SHADOW); gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.colorMask(false, false, false, false); gl.enable(gl.DEPTH_TEST); gl.enable(gl.CULL_FACE); gl.cullFace(gl.FRONT);
    gl.uniformMatrix4fv(this.shVP, false, lvp);
    for (const n of solid) if (n.shadow) this.draw(n, true);
    gl.useProgram(this.prog);
    gl.colorMask(true, true, true, true); if (this.post) { this.post.ensure(this.canvas.width, this.canvas.height); this.post.begin(); } else gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.uniform1f(this.u.uHDR, this.post ? 1 : 0);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    const bg = scene.bg || [0.9, 0.85, 0.75]; gl.clearColor(...bg, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.CULL_FACE);
    // Responsive framing (no black bars): preserve 16:9 horizontal framing on narrower/4:3/split-screen viewports.
    const aspect = this.canvas.width / this.canvas.height, baseFov = ((cam.fov || 38) * Math.PI) / 180;
    const vFov = aspect < 16 / 9 ? 2 * Math.atan(Math.tan(baseFov / 2) * (16 / 9) / aspect) : baseFov;
    const camDist = v3.len(v3.sub(cam.target, cam.eye)), near = Math.max(0.03, Math.min(0.6, camDist * 0.025)), far = Math.max(80, camDist * 4);
    const proj = m4.persp(vFov, aspect, near, far);
    const vp = m4.mul(proj, m4.lookAt(cam.eye, cam.target));
    gl.uniformMatrix4fv(this.u.uVP, false, vp);
    gl.uniformMatrix4fv(this.u.uLVP, false, lvp);
    gl.uniform3fv(this.u.uSun, sun); gl.uniform3fv(this.u.uSunCol, scene.sunCol || [1.85, 1.65, 1.35]);
    gl.uniform3fv(this.u.uSky, scene.sky || [0.26, 0.28, 0.32]); gl.uniform3fv(this.u.uGround, scene.ground || [0.16, 0.13, 0.10]);
    gl.uniform3fv(this.u.uEye, cam.eye); gl.uniform3fv(this.u.uBg, bg); gl.uniform1f(this.u.uFog, scene.fog ?? 0.04);
    gl.uniform1i(this.u.uTex, 0); gl.uniform1i(this.u.uSh, 1);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.shTex);
    for (const n of solid) this.draw(n, false);
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
    const [ex, ey, ez] = cam.eye;
    const d2 = (n) => { const dx = n.world[12] - ex, dy = n.world[13] - ey, dz = n.world[14] - ez; return dx * dx + dy * dy + dz * dz; };
    sprites.sort((a, b) => d2(b) - d2(a));
    for (const n of sprites) {
      if (n.mode === 4) {
        gl.enable(gl.CULL_FACE);
        gl.cullFace(gl.FRONT); this.draw(n, false);
        gl.cullFace(gl.BACK); this.draw(n, false);
        gl.disable(gl.CULL_FACE);
      } else this.draw(n, false);
    }
    gl.depthMask(true); gl.disable(gl.BLEND);
    if (this.post) {
      const fx = scene.fx || {};
      const fwd = v3.norm(v3.sub(cam.target, cam.eye));
      const fp = cam.focusPoint || scene.focusPoint;
      const focus = cam.focus ?? (fp ? Math.max(near + 0.05, v3.dot(v3.sub(fp, cam.eye), fwd)) : v3.len(v3.sub(cam.target, cam.eye)));
      this.post.finish({ focus, aperture: (cam.dof ?? fx.dof ?? 4.5) * this.canvas.height / 1080, grain: (this.still ? 0 : Math.floor(performance.now() / 83) % 12) * 7.1, vignette: fx.vignette ?? 0.82, near, far });
    }
    // Dedicated post-FX overlay pass: clears depth so callout cards/leaders never clip into the bench or blur in DOF.
    if (overlays.length) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
      gl.useProgram(this.prog);
      gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.disable(gl.CULL_FACE);
      gl.uniform1f(this.u.uHDR, 0);
      gl.uniformMatrix4fv(this.u.uVP, false, vp);
      gl.uniformMatrix4fv(this.u.uLVP, false, lvp);
      gl.uniform3fv(this.u.uSun, [0, 0.3, 0.95]); gl.uniform3fv(this.u.uSunCol, [0.0, 0.0, 0.0]);
      gl.uniform3fv(this.u.uSky, [1.0, 1.0, 1.0]); gl.uniform3fv(this.u.uGround, [1.0, 1.0, 1.0]);
      gl.uniform3fv(this.u.uEye, cam.eye); gl.uniform3fv(this.u.uBg, bg); gl.uniform1f(this.u.uFog, 0);
      gl.uniform1i(this.u.uTex, 0); gl.uniform1i(this.u.uSh, 1);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.shTex);
      const ovSolid = overlays.filter((n) => n.mode !== 2 && n.color[3] >= 1), ovSpr = overlays.filter((n) => !ovSolid.includes(n));
      for (const n of ovSolid) this.draw(n, false);
      if (ovSpr.length) {
        gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
        for (const n of ovSpr) this.draw(n, false);
        gl.depthMask(true); gl.disable(gl.BLEND);
      }
    }
  }
}
