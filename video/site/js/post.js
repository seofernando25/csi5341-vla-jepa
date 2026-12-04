// Post-processing: HDR scene target (MSAA, resolved), bloom, SSAO-lite, depth of field,
// ACES tone map, vignette and film grain. One fullscreen triangle per pass.
const FS_HEAD = `#version 300 es
precision highp float; in vec2 vUV; out vec4 o;`;
const VS = `#version 300 es
out vec2 vUV; void main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); vUV = p; gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }`;

const BRIGHT = FS_HEAD + `
uniform sampler2D uC; uniform vec2 uPx;
void main(){
  vec3 s = vec3(0.0);
  for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) s += texture(uC, vUV + vec2(i, j) * uPx * 2.0).rgb;
  s /= 9.0; float l = dot(s, vec3(0.2126, 0.7152, 0.0722));
  o = vec4(s * smoothstep(0.9, 2.2, l), 1.0);
}`;
const BLUR = FS_HEAD + `
uniform sampler2D uC; uniform vec2 uDir;
void main(){
  vec3 s = texture(uC, vUV).rgb * 0.227;
  float w[4] = float[](0.19459, 0.12162, 0.054054, 0.016216);
  for (int i = 1; i < 5; i++) { vec2 d = uDir * float(i) * 1.6; s += (texture(uC, vUV + d).rgb + texture(uC, vUV - d).rgb) * w[i - 1]; }
  o = vec4(s, 1.0);
}`;
const COMP = FS_HEAD + `
uniform sampler2D uC, uD, uB; uniform vec2 uPx; uniform vec4 uP; // uP: focus, aperture, grain seed, vignette
uniform float uNear, uFar;
float lin(float d){ return 2.0 * uNear * uFar / (uFar + uNear - (2.0 * d - 1.0) * (uFar - uNear)); }
float ign(vec2 p){ return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
vec3 aces(vec3 x){ return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
float coc(float z){
  float band = max(0.08, uP.x * 0.14);
  float dz = max(0.0, abs(z - uP.x) - band);
  return clamp(dz / max(z, 0.05) * uP.y, 0.0, 14.0);
}
void main(){
  float z0 = lin(texture(uD, vUV).r);
  // screen-space ambient occlusion (depth-difference, rotated disc)
  float ao = 0.0, rot = ign(gl_FragCoord.xy) * 6.2832, rad = clamp(0.35 / z0, 3.0, 26.0);
  for (int i = 0; i < 10; i++) {
    float a = rot + float(i) * 2.399, r = rad * sqrt((float(i) + 0.5) / 10.0);
    float zs = lin(texture(uD, vUV + vec2(cos(a), sin(a)) * r * uPx).r), dz = z0 - zs;
    ao += smoothstep(0.004, 0.03, dz) * (1.0 - smoothstep(0.08, 0.5, dz));
  }
  ao = 1.0 - clamp(ao / 10.0 * 1.15, 0.0, 0.75);
  // depth of field: only blur genuinely out-of-focus pixels; smooth depth weight prevents edge shimmer
  float c0 = coc(z0); vec3 acc = texture(uC, vUV).rgb; float wsum = 1.0;
  if (c0 > 0.5) {
    for (int i = 0; i < 20; i++) {
      float a = rot + float(i) * 2.399, r = sqrt((float(i) + 0.5) / 20.0) * c0;
      vec2 uv = vUV + vec2(cos(a), sin(a)) * r * uPx; float zs = lin(texture(uD, uv).r), cs = coc(zs);
      float fg = smoothstep(-0.02, 0.02, z0 - zs);
      float w = mix(smoothstep(0.0, 1.0, cs / max(r, 0.5)), 1.0, fg);
      acc += texture(uC, uv).rgb * w; wsum += w;
    }
  }
  vec3 col = acc / wsum * mix(1.0, ao, 0.9);
  col += texture(uB, vUV).rgb * 0.32;
  col = aces(col * 1.05);
  vec2 q = vUV - 0.5; col *= 1.0 - uP.w * dot(q, q) * 1.6;
  if (uP.z > 0.0) col += (ign(gl_FragCoord.xy + uP.z) - 0.5) * 0.008;
  o = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
}`;

export class Post {
  constructor(r) {
    this.r = r; const gl = r.gl;
    this.hdr = !!gl.getExtension('EXT_color_buffer_float');
    this.progs = { bright: r.program(VS, BRIGHT), blur: r.program(VS, BLUR), comp: r.program(VS, COMP) };
    this.vao = gl.createVertexArray();
    this.size = [0, 0];
  }
  tex(w, h, fmt, filter = this.r.gl.LINEAR) {
    const gl = this.r.gl, t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texStorage2D(gl.TEXTURE_2D, 1, fmt, w, h);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }
  fbo(...atts) {
    const gl = this.r.gl, f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    for (const [a, t, rb] of atts) rb ? gl.framebufferRenderbuffer(gl.FRAMEBUFFER, a, gl.RENDERBUFFER, t) : gl.framebufferTexture2D(gl.FRAMEBUFFER, a, gl.TEXTURE_2D, t, 0);
    return f;
  }
  ensure(w, h) { // (re)allocate every target for a w x h canvas
    if (this.size[0] === w && this.size[1] === h) return;
    const gl = this.r.gl, fmt = this.hdr ? gl.RGBA16F : gl.RGBA8; this.size = [w, h];
    const rb = (f) => { const b = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, b); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, 4, f, w, h); return b; };
    this.msC = rb(fmt); this.msD = rb(gl.DEPTH_COMPONENT24);
    this.msFb = this.fbo([gl.COLOR_ATTACHMENT0, this.msC, true], [gl.DEPTH_ATTACHMENT, this.msD, true]);
    this.colT = this.tex(w, h, fmt); this.depT = this.tex(w, h, gl.DEPTH_COMPONENT24, gl.NEAREST);
    this.resFb = this.fbo([gl.COLOR_ATTACHMENT0, this.colT], [gl.DEPTH_ATTACHMENT, this.depT]);
    const bw = Math.max(2, w >> 2), bh = Math.max(2, h >> 2); this.bs = [bw, bh];
    this.bA = this.tex(bw, bh, fmt); this.bB = this.tex(bw, bh, fmt);
    this.fA = this.fbo([gl.COLOR_ATTACHMENT0, this.bA]); this.fB = this.fbo([gl.COLOR_ATTACHMENT0, this.bB]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }
  begin() { const gl = this.r.gl; gl.bindFramebuffer(gl.FRAMEBUFFER, this.msFb); }
  loc(prog, name) {
    const m = prog._u || (prog._u = {});
    return name in m ? m[name] : (m[name] = this.r.gl.getUniformLocation(prog, name));
  }
  pass(prog, fb, w, h, binds, uni) {
    const gl = this.r.gl; gl.useProgram(prog); gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(0, 0, w, h);
    for (let i = 0; i < binds.length; i++) {
      const [name, tex] = binds[i];
      gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(this.loc(prog, name), i);
    }
    for (const [k, v] of Object.entries(uni || {})) {
      const l = this.loc(prog, k);
      if (v.length === 2) gl.uniform2fv(l, v);
      else if (v.length === 4) gl.uniform4fv(l, v);
      else gl.uniform1f(l, v);
    }
    gl.bindVertexArray(this.vao); gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  // Resolve the MSAA target and compose to the canvas. fx: {focus, aperture, grain, vignette}
  finish(fx) {
    const gl = this.r.gl, [w, h] = this.size, [bw, bh] = this.bs;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.msFb); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.resFb);
    gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT, gl.NEAREST);
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE);
    const P = this.progs;
    this.pass(P.bright, this.fA, bw, bh, [['uC', this.colT]], { uPx: [1 / w, 1 / h] });
    this.pass(P.blur, this.fB, bw, bh, [['uC', this.bA]], { uDir: [1 / bw, 0] });
    this.pass(P.blur, this.fA, bw, bh, [['uC', this.bB]], { uDir: [0, 1 / bh] });
    this.pass(P.blur, this.fB, bw, bh, [['uC', this.bA]], { uDir: [2 / bw, 0] });
    this.pass(P.blur, this.fA, bw, bh, [['uC', this.bB]], { uDir: [0, 2 / bh] });
    this.pass(P.comp, null, w, h, [['uC', this.colT], ['uD', this.depT], ['uB', this.bA]], { uPx: [1 / w, 1 / h], uP: [fx.focus, fx.aperture, fx.grain, fx.vignette], uNear: fx.near ?? 0.03, uFar: fx.far ?? 80 });
    gl.enable(gl.DEPTH_TEST);
  }
}
