// The world: a heart, its ECG, and a brain that holds the real network (net.js). See README.md.
import * as THREE from "three";
import { EffectComposer } from "./lib/postprocessing/EffectComposer.js";
import { RenderPass } from "./lib/postprocessing/RenderPass.js";
import { Pass, FullScreenQuad } from "./lib/postprocessing/Pass.js";
import { UnrealBloomPass } from "./lib/postprocessing/UnrealBloomPass.js";
const { D, bytes, run, rhythm, strips } = NET, $ = i => document.getElementById(i);
const css = getComputedStyle(document.documentElement), C = n => css.getPropertyValue("--" + n).trim(), LINE = "#2f3642";
const INK = C("ink"), SHAPE = C("shape"), RHYTHM = C("rhythm"), BOTH = C("both"), CLS = { N: INK, S: RHYTHM, V: SHAPE };
const NAME = { N: "Normal", S: "Early", V: "Ventricular" }, SAY = { N: "normal", S: "early", V: "ventricular" };
const calm = matchMedia("(prefers-reduced-motion:reduce)").matches, small = () => innerWidth <= 820, LITE = matchMedia("(pointer:coarse)").matches || innerWidth <= 820, tall = () => innerHeight > innerWidth;
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const FS = 360, LEN = 7200, rand = a => a[Math.random() * a.length | 0], clamp = (v, a, b) => Math.min(b, Math.max(a, v)), ease = t => t * t * (3 - 2 * t);

/* ---------- state ---------- */
let place = "home", strip = strips[0], pos = 300, beat = strip.beats[0], out = run(beat.spec, beat.t), since = 9, epoch = D.replay ? D.replay.epochs : 0, sel = -1, shift = 0, replayTimer = 0, clock = 0;
const cut = {};
const R = D.replay, rAct = R && bytes(R.act), rEdge = R && bytes(R.edges), rP = R && NET.f16(R.probs);
{ let k = 0; for (const s of strips) { s.hi = Math.max(1, ...s.x); s.lo = Math.min(-.8, ...s.x); } for (const s of strips) for (const b of s.beats) b.id = k++; }
const TOTAL = strips.reduce((n, s) => n + s.beats.length, 0), learning = () => place === "learn" && R;
function result(b) {
  if (!learning()) return run(b.spec, b.t, cut);
  const k = epoch * TOTAL + b.id, P = [...rP.slice(k * 3, k * 3 + 3)], act = new Float32Array(123);
  for (let i = 0; i < 120; i++) act[i] = rAct[k * 120 + i] / 255;
  act.set(P, 120); return { ...run(b.spec, b.t), P, call: NET.call(P), act };
}

/* ---------- scene ---------- */
const sc = $("scene"), CPU = { willReadFrequently: true }; let gl;   // small charts are drawn without the graphics chip, whose first 2D drawing froze the page while it loaded
try { gl = new THREE.WebGLRenderer({ canvas: sc, antialias: LITE, powerPreference: "high-performance" }); } catch (e) { document.body.classList.add("flat"); throw e; }   // without WebGL the text still reads, and a note says why nothing moves
gl.debug.checkShaderErrors = false; gl.outputColorSpace = THREE.LinearSRGBColorSpace;               // the shaders below write screen colours directly
let ratio = Math.min(devicePixelRatio, LITE ? 1.75 : 2);        // phones: fewer pixels and no bloom pass
if (window.KEEP) window.GLI = gl;                                // tests only
const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(35, 1, .8, 4000), brainAt = new THREE.Group(), brain = new THREE.Group(), heart = new THREE.Group();
scene.add(brainAt, heart); brainAt.add(brain); brain.position.set(0, -14, -18); brainAt.rotation.y = -1.25;
const raw = c => new THREE.Color(c).convertLinearToSRGB(), v3 = (x, y, z) => new THREE.Vector3(x, y, z);
const at = (x, y, z) => new THREE.Vector3(x, z, -y);            // scanner axes to screen axes
const XYZ = D.neurons.map(p => at(...p));
const LAYER = i => i < 8 ? 0 : i < 16 ? 1 : i < 48 ? 2 : i < 56 ? 3 : i < 120 ? 4 : 5;
const colorOf = i => [SHAPE, SHAPE, SHAPE, RHYTHM, BOTH, null][LAYER(i)] || CLS["NSV"[i - 120]];
const FIRE = [0, 0, .28, .28, .58, .9];                          // seconds after the beat that each layer answers

/* ---------- one studio light for everything: a warm softbox overhead, a cool strip on the right, both fixed in the world ---------- */
const STUDIO = `const vec3 WARM=vec3(1.,.914,.863),COOL=vec3(.749,.831,.949),KEY=vec3(-.462,.812,.357),KX=vec3(.611,0.,.791),KY=vec3(-.643,-.584,.496),SIDE=vec3(.878,.08,.472);
  float lit(vec3 n){return max(0.,(dot(n,KEY)+.3)/1.3);}
  float softbox(vec3 r,float s){float d=dot(r,KEY);vec2 q=abs(vec2(dot(r,KX),dot(r,KY)))/max(.05,d)-vec2(.44,.19);return d>0.?1.-smoothstep(-s,s,length(max(q,0.))+min(max(q.x,q.y),0.)):0.;}
  float strip(vec3 r,float s){float d=dot(r,SIDE);return d>0.?(1.-smoothstep(-s,s,abs(r.x*.472-r.z*.878)/d-.2))*(1.-smoothstep(.5,.95,abs(r.y))):0.;}`;
const NOISE3 = `float h3(vec3 x){return fract(sin(dot(x,vec3(12.99,78.23,37.72)))*43758.5);}
  float ns(vec3 x){vec3 i=floor(x),f=fract(x);f=f*f*(3.-2.*f);return mix(mix(mix(h3(i),h3(i+vec3(1,0,0)),f.x),mix(h3(i+vec3(0,1,0)),h3(i+vec3(1,1,0)),f.x),f.y),mix(mix(h3(i+vec3(0,0,1)),h3(i+vec3(1,0,1)),f.x),mix(h3(i+vec3(0,1,1)),h3(i+vec3(1,1,1)),f.x),f.y),f.z);}`;

// One round of Loop subdivision, so the cortex shows no flat facets on a large screen
function subdivide(g, ix) {
  const names = ["position", "sulc", "reg"], size = [3, 1, 4], n = g.attributes.position.count, W = 8, src = new Float32Array(n * W), edges = new Map(), list = [];
  names.forEach((k, a) => { const o = [0, 3, 4][a], q = g.attributes[k].array; for (let i = 0; i < n; i++) for (let w = 0; w < size[a]; w++) src[i * W + o + w] = q[i * size[a] + w]; });
  const key = (a, b) => a < b ? a * 65536 + b : b * 65536 + a;
  for (let f = 0; f < ix.length; f += 3) for (let k = 0; k < 3; k++) { const a = ix[f + k], b = ix[f + (k + 1) % 3], q = key(a, b); let e = edges.get(q); if (e === undefined) { edges.set(q, e = list.length); list.push([a, b]); } list[e].push(ix[f + (k + 2) % 3]); }
  const N = n + list.length, out = new Float32Array(N * W), sum = new Float32Array(n * W), deg = new Uint16Array(n), rim = new Uint8Array(n), t = new Uint32Array(ix.length * 4);
  list.forEach(([a, b, c, d], e) => { const two = d !== undefined; for (let w = 0; w < W; w++) { const A = src[a * W + w], B = src[b * W + w]; out[(n + e) * W + w] = two ? .375 * (A + B) + .125 * (src[c * W + w] + src[d * W + w]) : .5 * (A + B); sum[a * W + w] += B; sum[b * W + w] += A; } deg[a]++; deg[b]++; if (!two) rim[a] = rim[b] = 1; });
  for (let i = 0; i < n; i++) { const d = deg[i], u = d === 3 ? 3 / 16 : 3 / (8 * d); for (let w = 0; w < W; w++) out[i * W + w] = rim[i] || !d ? src[i * W + w] : (1 - d * u) * src[i * W + w] + u * sum[i * W + w]; }
  for (let f = 0, k = 0; f < ix.length; f += 3) { const a = ix[f], b = ix[f + 1], c = ix[f + 2], x = n + edges.get(key(a, b)), y = n + edges.get(key(b, c)), z = n + edges.get(key(c, a)); for (const v of [a, x, z, b, y, x, c, z, y, x, y, z]) t[k++] = v; }
  names.forEach((k, a) => { const o = [0, 3, 4][a], q = new Float32Array(N * size[a]); for (let i = 0; i < N; i++) for (let w = 0; w < size[a]; w++) q[i * size[a] + w] = out[i * W + o + w]; g.setAttribute(k, new THREE.BufferAttribute(q, size[a])); });
  g.setIndex(new THREE.BufferAttribute(t, 1));
}

// Regions of cortex, tinted when their chapter is on
const REGIONS = [{ at: at(0, -92, 0), r: 44, c: SHAPE }, { at: at(-58, -20, 6), r: 26, c: RHYTHM }, { at: at(-38, -34, 54), r: 34, c: BOTH }, { at: at(0, 58, 14), r: 30, c: INK }];
{
  const q = new Int16Array(bytes(D.brain.v).buffer), n = q.length / 3, p = new Float32Array(n * 3), reg = new Float32Array(n * 4), s = Float32Array.from(bytes(D.brain.s), v => v / 255), v = new THREE.Vector3();
  for (let i = 0; i < n; i++) {
    v.copy(at(q[i * 3] / 200, q[i * 3 + 1] / 200, q[i * 3 + 2] / 200)); v.toArray(p, i * 3);
    REGIONS.forEach((g, k) => { const m = Math.min(v.distanceTo(g.at), k === 1 || k === 2 ? v.distanceTo(new THREE.Vector3(-g.at.x, g.at.y, g.at.z)) : 1e9); reg[i * 4 + k] = 1 - Math.min(1, Math.max(0, (m / g.r - .7) / .45)); });
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(p, 3)); g.setAttribute("sulc", new THREE.BufferAttribute(s, 1)); g.setAttribute("reg", new THREE.BufferAttribute(reg, 4));
  const ix = new Uint16Array(bytes(D.brain.t).buffer); if (LITE) g.setIndex(new THREE.BufferAttribute(ix, 1)); else subdivide(g, ix); g.computeVertexNormals();
  var skin = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
    uniforms: { on: { value: new THREE.Vector4() }, act: { value: new THREE.Vector4() }, c: { value: REGIONS.map(r => new THREE.Color(r.c).convertLinearToSRGB()) }, fade: { value: 1 } },
    vertexShader: `attribute float sulc;attribute vec4 reg;varying float s;varying vec4 r;varying vec3 n,e;void main(){s=sulc;r=reg;vec4 w=modelMatrix*vec4(position,1.);n=mat3(modelMatrix)*normal;e=cameraPosition-w.xyz;gl_Position=projectionMatrix*(modelViewMatrix*vec4(position,1.));}`,
    // frosted glass: a bright edge with a little thin-film colour, a dark line inside it where the wall is thickest, and a soft body that shows every fold
    fragmentShader: STUDIO + `uniform vec4 on,act;uniform vec3 c[4];uniform float fade;varying float s;varying vec4 r;varying vec3 n,e;
    void main(){vec3 N=normalize(n),E=normalize(e),R=reflect(-E,N);float f=max(0.,1.-abs(dot(N,E))),groove=smoothstep(.45,.95,s);
    float edge=smoothstep(.62,.98,f),wall=smoothstep(.3,.6,f)*(1.-smoothstep(.6,.82,f));
    vec4 w=r*on;float t=max(max(w.x,w.y),max(w.z,w.w));vec3 tint=(c[0]*w.x+c[1]*w.y+c[2]*w.z+c[3]*w.w)/max(.001,w.x+w.y+w.z+w.w);
    vec3 glass=mix(COOL,tint,t*.7)*(.5*edge*edge+.55*f*f+.022)+mix(COOL,WARM,.35)*softbox(R,.3)*(.07+.6*f)+COOL*strip(R,.14)*(.08+.4*f);
    float body=lit(N);glass=glass*.62+mix(vec3(.10,.15,.27),vec3(.32,.36,.5),body)*(.10+.34*body*body)*(1.-.72*smoothstep(.35,.9,s))*(.35+.65*(1.-f))+vec3(.35,.5,1.)*pow(max(0.,dot(N,normalize(vec3(.55,.2,-.8)))),2.)*.28;
    glass=glass*mix(vec3(1.),(.5+.5*cos(6.283*(f*1.15+vec3(.02,.33,.62))+s*2.2))*1.35,.3*smoothstep(.15,.8,f))+WARM*softbox(R,.1)*.2;
    vec3 glow=c[0]*r.x*act.x+c[1]*r.y*act.y+c[2]*r.z*act.z+c[3]*r.w*act.w;
    gl_FragColor=vec4((glass*(1.+t*.4)+tint*t*.06+glow*(.05+.4*f*f+.08*groove))*fade,(.12+.28*wall+.24*groove)*min(1.,fade*fade));}`
  });
  var shell = [];
  const pre = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ colorWrite: false, transparent: true })); pre.renderOrder = 5;
  const m = new THREE.Mesh(g, skin); m.renderOrder = 6; brain.add(pre, m); shell.push(pre, m);
}

// Every connection between units: a soft ribbon that faces the camera, as wide as its real strength
const LINKS = [[0, 16, 16, 32], [16, 32, 56, 64], [48, 8, 56, 64], [56, 64, 120, 3]], links = [];
LINKS.forEach(([a, n, b, m], l) => { for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) links.push([a + i, b + j, l]); });
const edgeNow = D.edges.flatMap(e => [...NET.f16(e)]), TEX = 64, tex = new Float32Array(TEX * TEX * 4), texture = new THREE.DataTexture(tex, TEX, TEX, THREE.RGBAFormat, THREE.FloatType);
const SEG = LITE ? 10 : 24, linkIx = new Uint32Array(links.length * SEG * 6); let fibreG;
{
  const nV = links.length * (SEG + 1) * 2, p = new Float32Array(nV * 3), tan = new Float32Array(nV * 3), k = new Float32Array(nV * 3), col = new Float32Array(nV * 3);
  let v = 0; const P = v3(), T = v3(), c = new THREE.Color(), c2 = new THREE.Color();
  links.forEach(([a, b], e) => {
    const s = XYZ[a], z = XYZ[b], q = new THREE.QuadraticBezierCurve3(s, s.clone().add(z).multiplyScalar(.5).lerp(v3(0, 14, 16), .3), z);
    for (let i = 0; i <= SEG; i++) { const t = i / SEG; q.getPoint(t, P); q.getTangent(t, T); c.copy(raw(colorOf(a))).lerp(c2.copy(raw(colorOf(b))), t); for (const side of [-1, 1]) { P.toArray(p, v * 3); T.toArray(tan, v * 3); c.toArray(col, v * 3); k.set([side, t, e], v * 3); v++; } }
  });
  const g = fibreG = new THREE.BufferGeometry(), A = (n, a) => g.setAttribute(n, new THREE.BufferAttribute(a, 3)); A("position", p); A("tan", tan); A("pos2", p.slice()); A("tan2", tan.slice()); A("k", k); A("col", col); g.setIndex(new THREE.BufferAttribute(linkIx, 1).setUsage(THREE.DynamicDrawUsage));
  var fibre = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcColorFactor, uniforms: { dim: { value: 1 }, tex: { value: texture }, now: { value: 9 }, mo: { value: 0 }, px: { value: .001 } },
    // texture: strength, activity, start time, highlight
    vertexShader: `uniform sampler2D tex;uniform float now,px,mo;attribute vec3 tan,k,col,pos2,tan2;varying vec3 c;varying float glow,str,hi,v,thin;
    void main(){vec4 d=texture2D(tex,(vec2(mod(k.z,64.),floor(k.z/64.))+.5)/64.);str=d.r;hi=d.a;v=k.x;float dt=now-d.b-k.y*.27;
    glow=d.g*(exp(-dt*dt*400.)+(dt>0.?.55*exp(-dt*2.2):0.));c=col;
    vec4 m=modelViewMatrix*vec4(mix(position,pos2,mo),1.);vec3 n=normalize(cross(mat3(modelViewMatrix)*mix(tan,tan2,mo),m.xyz));
    float rad=(.5+1.5*str*str+1.1*glow)*(hi>1.5?1.5:1.),least=px*max(.1,-m.z);thin=min(1.,rad/least);m.xyz+=n*k.x*max(rad,least);gl_Position=projectionMatrix*m;}`,
    fragmentShader: `uniform float dim;varying vec3 c;varying float glow,str,hi,v,thin;void main(){float s=max(0.,1.-v*v),g=clamp(glow*1.4+(hi>1.5?.6:0.),0.,1.);vec3 k=c*c;gl_FragColor=vec4(mix(k,c,g*.12)*(.06+.12*str+.15*g+(hi>1.5?.3:0.))*min(hi,1.)*dim*thin*(s*s*.55+pow(s,8.)*.6),1.);}`
  });
  const m = new THREE.Mesh(g, fibre); m.renderOrder = 1; m.frustumCulled = false; brain.add(m);
}

// Neurons: a cell body that flares into curved, tapering dendrites
let cells;
{
  const p = [], n = [], rnd = (s => () => (s = s * 16807 % 2147483647) / 2147483647)(11), DIR = Array.from({ length: 6 }, (_, i) => { const y = 1 - 2 * (i + .5) / 6, a = i * 2.4, r = Math.sqrt(1 - y * y); return v3(r * Math.cos(a), y, r * Math.sin(a)); });
  const add = g => { const u = g.index ? g.toNonIndexed() : g; for (const x of u.attributes.position.array) p.push(x); for (const x of u.attributes.normal.array) n.push(x); };
  const body = new THREE.SphereGeometry(1, LITE ? 10 : 28, LITE ? 7 : 20), q = body.attributes.position, w = v3();
  for (let i = 0; i < q.count; i++) { w.fromBufferAttribute(q, i).normalize(); w.multiplyScalar(.86 + DIR.reduce((s, d) => s + .5 * Math.exp(7 * (w.dot(d) - 1)), 0)); q.setXYZ(i, w.x, w.y, w.z); } body.computeVertexNormals(); add(body);
  const branch = (from, dir, len, r0, deep) => {
    const bend = v3(rnd() - .5, rnd() - .5, rnd() - .5).multiplyScalar(len * .55), c = new THREE.QuadraticBezierCurve3(from, from.clone().addScaledVector(dir, len * .55), from.clone().addScaledVector(dir, len).add(bend)), S = LITE ? 4 : 10, R = LITE ? 4 : 8, g = new THREE.TubeGeometry(c, S, 1, R), a = g.attributes.position, m = v3();
    for (let i = 0; i <= S; i++) { const t = i / S, r = r0 * (1 - t) ** 1.25 + .02 + .1 * r0 * Math.exp(-t * 14); c.getPointAt(t, m); for (let j = 0; j <= R; j++) { const k = i * (R + 1) + j; w.fromBufferAttribute(a, k).sub(m).multiplyScalar(r).add(m); a.setXYZ(k, w.x, w.y, w.z); } } add(g);
    if (deep) for (const s of [-1, 1]) { const t = .5; branch(c.getPointAt(t), dir.clone().add(v3(rnd() - .5, rnd() - .5, rnd() - .5).multiplyScalar(1.5)).normalize(), len * .55, r0 * .33, false); if (LITE) break; }
  };
  DIR.forEach(d => branch(d.clone().multiplyScalar(.95), d, 2.1 + rnd() * 1.5, .34, true));
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(p, 3)); g.setAttribute("normal", new THREE.Float32BufferAttribute(n, 3));
  cells = new THREE.InstancedMesh(g, new THREE.ShaderMaterial({
    vertexShader: `varying vec3 n,c,e,o;varying float r;void main(){c=instanceColor;o=position;r=length(position);n=mat3(modelMatrix)*(mat3(instanceMatrix)*normal);vec4 m=modelMatrix*(instanceMatrix*vec4(position,1.));e=cameraPosition-m.xyz;gl_Position=projectionMatrix*(viewMatrix*m);}`,
    // a soft membrane, lit from inside when it fires
    fragmentShader: STUDIO + NOISE3 + `varying vec3 n,c,e,o;varying float r;void main(){vec3 E=normalize(e),N=normalize(n);float a=.5,b=.5;${LITE ? "" : "a=ns(o*5.);b=ns(o*5.+vec3(.35,0.,0.));N=normalize(N-(vec3(b,ns(o*5.+vec3(0.,.35,0.)),ns(o*5.+vec3(0.,0.,.35)))-a)*.26);"}
      vec3 R=reflect(-E,N),deep=c*c*(.25+.75*c);float l=lit(N),f=max(0.,1.-abs(dot(N,E))),core=1.-smoothstep(.2,1.5,r),hot=max(c.r,max(c.g,c.b));
      vec3 k=deep*(.16+.85*l)*(.75+.5*a)+c*pow(f,2.6)*(.55+.5*hot)+deep*core*core*(.4+1.5*hot*hot)+mix(c,vec3(1.),.3)*core*core*core*hot*hot*.32;
      k+=WARM*softbox(R,1.1)*(.07+.22*f)+COOL*strip(R,.2)*(.1+.4*f)+mix(c,COOL,.45)*pow(f,3.)*.55+c*.1*(b-.3)+mix(c,vec3(.3,.42,.75),.5)*.2*(1.-hot);gl_FragColor=vec4(k,1.);}`
  }), 123);
  cells.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(369), 3); cells.renderOrder = 2; cells.frustumCulled = false; brain.add(cells);
}
const spin = XYZ.map((_, i) => new THREE.Quaternion().setFromEuler(new THREE.Euler(i * 1.3, i * 2.1, i * .7))), PALE = new THREE.Color("#2c3442").convertLinearToSRGB(), RGB = XYZ.map((_, i) => new THREE.Color(colorOf(i)).convertLinearToSRGB());
// Soft light around each firing neuron
const halo = new THREE.Points(new THREE.BufferGeometry().setFromPoints(XYZ), new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending, uniforms: { px: { value: 1 } },
  vertexShader: `uniform float px;attribute float a;attribute vec3 c;varying vec3 k;void main(){k=c*c*min(a,1.);vec4 m=modelViewMatrix*vec4(position,1.);gl_Position=projectionMatrix*m;gl_PointSize=px*(8.+22.*a)/-m.z*step(.02,a);}`,
  fragmentShader: `varying vec3 k;void main(){float d=length(gl_PointCoord-.5)*2.;gl_FragColor=vec4(k*pow(max(0.,1.-d),2.4)*.6,1.);}`
}));
halo.geometry.setAttribute("a", new THREE.BufferAttribute(new Float32Array(123), 1)); halo.geometry.setAttribute("c", new THREE.Float32BufferAttribute(RGB.flatMap(c => c.toArray()), 3)); halo.renderOrder = 7; halo.frustumCulled = false; brain.add(halo);
const M = new THREE.Matrix4(), SC = new THREE.Vector3(), K = new THREE.Color();
let mo = 0; const FLAT = XYZ.map(p => p.clone()), PV = v3(), spot = i => PV.lerpVectors(XYZ[i], FLAT[i], mo);   // mo: 0 in the brain, 1 unfolded into layers
const flare = i => { const dt = since - FIRE[LAYER(i)]; return dt < 0 ? 0 : Math.min(1, dt / .06) * Math.exp(-Math.max(0, dt - .06) * 1.6); };
function drawCells() {
  const calmer = learning() ? Math.min(1, 700 / drawn) : 1;   // an untrained network fires everywhere at once, which would read as a flash
  for (let i = 0; i < 123; i++) {
    const L = LAYER(i), off = (cut.shape && L < 3) || (cut.rhythm && L === 3), a = off ? 0 : out.act[i] * flare(i) * calmer, big = L === 5 ? 2.5 : L < 4 ? 1.25 : 1;
    SC.setScalar(big * (.8 + 1.5 * a) * (i === sel ? 1.7 : 1) * (1 + (L === 5 ? -.45 : .3) * mo)); M.compose(spot(i), spin[i], SC); PV.toArray(halo.geometry.attributes.position.array, i * 3); cells.setMatrixAt(i, M);
    K.copy(PALE).lerp(RGB[i], off ? .05 : Math.min(1, .42 + .3 * mo + .58 * a + (i === sel))); K.toArray(cells.instanceColor.array, i * 3); halo.geometry.attributes.a.array[i] = (a * (L === 5 ? 1.6 : 1) + (i === sel ? .6 : 0));
  }
  halo.geometry.attributes.a.needsUpdate = halo.geometry.attributes.position.needsUpdate = true;
  cells.instanceMatrix.needsUpdate = cells.instanceColor.needsUpdate = true;
}
let drawn = 1;
const strengths = () => { if (!learning()) return edgeNow; const n = links.length; return Array.from(rEdge.subarray(epoch * n, epoch * n + n), v => v / 255); };
function wire() {
  const s = strengths(); let n = 0;
  links.forEach(([a, b, l], e) => {
    const k = e * 4, off = (cut.shape && l < 2) || (cut.rhythm && l === 2), mine = sel < 0 ? 1 : a === sel || b === sel ? 2 : .14;
    tex[k] = Math.min(1, s[e]); tex[k + 1] = off ? 0 : Math.min(1, out.act[a] * (.25 + s[e])); tex[k + 2] = [.02, .3, .3, .62][l]; tex[k + 3] = off ? .16 : mine;
    if (s[e] > .1) for (let i = 0; i < SEG; i++) { const a0 = (e * (SEG + 1) + i) * 2; linkIx[n++] = a0; linkIx[n++] = a0 + 1; linkIx[n++] = a0 + 2; linkIx[n++] = a0 + 1; linkIx[n++] = a0 + 3; linkIx[n++] = a0 + 2; }
  });
  texture.needsUpdate = fibreG.index.needsUpdate = true; fibreG.setDrawRange(0, n); drawn = n / SEG / 6;          // faded connections cost nothing to draw
}

/* ---------- experiment chart: one fold-out per change, in the order of D.log ---------- */
const WIN = D.log.findIndex(r => r.win), rows = [...document.querySelectorAll("#log details")];
rows.forEach((d, i) => { const r = D.log[i], s = d.querySelector("summary"); d.classList.toggle("win", i === WIN); s.lastElementChild.textContent = r.text; s.firstElementChild.setAttribute("aria-label", `Average score ${mean(r.v).toFixed(3)} over ${r.v.length} runs.`); d.addEventListener("toggle", () => { drawRow(i); spotlight(); }); });
function plot(c) {                                                  // a chart canvas with the gridlines behind it
  const w = c.clientWidth, h = c.clientHeight, d = Math.min(2, devicePixelRatio), g = c.getContext("2d", CPU), X = v => 12 + v / .4 * (w - 28); c.width = w * d; c.height = h * d; g.scale(d, d);
  const grid = to => { g.strokeStyle = LINE; for (const v of [0, .1, .2, .3, .4]) { g.beginPath(); g.moveTo(X(v), 0); g.lineTo(X(v), to); g.stroke(); } }; return [g, X, grid, w, h];
}
function drawRow(i) {
  const [g, X, grid, w, h] = plot(rows[i].querySelector("canvas")), r = D.log[i], y = 44, win = i === WIN, ref = +rows[i].dataset.ref; grid(h);
  if (rows[i].open && ref) { g.strokeStyle = C("soft"); g.lineWidth = 1.5; g.strokeRect(X(ref) - 3.5, y - 15, 7, 30); }
  g.fillStyle = win ? RHYTHM : INK; g.globalAlpha = .45; for (const v of r.v) { g.beginPath(); g.arc(X(v), y, 6, 0, 7); g.fill(); } g.globalAlpha = 1; g.fillRect(X(mean(r.v)) - 2.5, y - 14, 5, 28);
  if (win) { g.font = "700 15px Geist"; g.textBaseline = "middle"; const t = "Beat the scatter", q = X(Math.max(...r.v)) + 16; if (q + 120 < w) g.fillText(t, q, y); }
}
function drawLog() {
  rows.forEach((_, i) => drawRow(i)); const [g, X, grid] = plot($("axis")); grid(6);
  g.textBaseline = "middle"; g.textAlign = "center"; g.fillStyle = C("soft"); g.font = "500 14px Geist"; for (const v of [0, .1, .2, .3, .4]) g.fillText(v.toFixed(1), X(v), 22);
}

/* ---------- the heart ---------- */
const HV = new Int16Array(bytes(HEART.v).buffer), HW = bytes(HEART.w), hN = HV.length / 3;
let beatKind = "N", beatT = 9;                                   // the beat now crossing the heart, and seconds since it began
const ORIGIN = { N: v3(-30, 42, -2), S: v3(26, 32, -14), V: v3(30, -44, 14) };
{
  const p = Float32Array.from(HV, v => v / 200), w = new Float32Array(hN * 4); for (let i = 0; i < w.length; i++) w[i] = HW[i] / 255;
  const g = new THREE.BufferGeometry(), ix = new Uint32Array(bytes(HEART.t).buffer), a = new Float32Array(hN * 2), v = v3(), c = v3(), rings = [];
  // The arteries come last in the file, in rings of 8. The muscle before them is stored inside out, so its triangles are turned round.
  let body = hN; while (body && HW[body * 4 - 1] === 255 && !HW[body * 4 - 2]) body -= 8;
  for (let i = 0; i < ix.length; i += 3) if (ix[i] < body) [ix[i], ix[i + 1]] = [ix[i + 1], ix[i]];
  const smooth = (x, w, times) => { const o = x.slice(), sum = new Float32Array(x.length), n = new Float32Array(hN), end = ix.length; for (let i = 0; i < end; i++) n[ix[i]]++; while (times--) { sum.fill(0); for (let i = 0; i < end; i += 3) for (let j = 0; j < 3; j++) { const p = ix[i + j] * w, q = ix[i + (j + 1) % 3] * w; for (let m = 0; m < w; m++) sum[p + m] += o[q + m]; } for (let i = 0; i < body; i++) for (let m = 0; m < w; m++) o[i * w + m] = (o[i * w + m] + sum[i * w + m] / n[i]) / 2; } return o; };
  const bore = w.slice(); p.set(smooth(p, 3, 4)); w.set(smooth(w, 4, 6)); for (let i = 3; i < w.length; i += 4) w[i] = bore[i]; const soft = smooth(p, 3, 18);
  g.setAttribute("position", new THREE.BufferAttribute(p, 3)); g.setAttribute("w", new THREE.BufferAttribute(w, 4)); g.setAttribute("a", new THREE.BufferAttribute(a, 2)); g.setIndex(new THREE.BufferAttribute(ix, 1)); g.computeVertexNormals();
  // a: how deep in a crease each point lies, and how near an artery. The muscle swells a little there, so the arteries sit in it, and their ends dive under.
  const n = g.attributes.normal.array, near = r => { let k = 0, best = 1e9; for (let i = 0; i < body; i++) { const d = (p[i * 3] - r.x) ** 2 + (p[i * 3 + 1] - r.y) ** 2 + (p[i * 3 + 2] - r.z) ** 2; if (d < best) { best = d; k = i; } if (d > 49) continue; const u = ease(clamp((7 - Math.sqrt(d)) / 5.5, 0, 1)); if (u > a[i * 2 + 1]) a[i * 2 + 1] = u; } return k; };
  for (let i = 0; i < body; i++) a[i * 2] = clamp(((soft[i * 3] - p[i * 3]) * n[i * 3] + (soft[i * 3 + 1] - p[i * 3 + 1]) * n[i * 3 + 1] + (soft[i * 3 + 2] - p[i * 3 + 2]) * n[i * 3 + 2]) / 1.1, -1, 1);
  for (let i = body; i < hN; i += 8) { c.set(0, 0, 0); for (let j = 0; j < 8; j++) c.add(v.fromArray(p, (i + j) * 3)); rings.push(c.multiplyScalar(1 / 8).clone()); }
  const foot = rings.map(near), end = i => !rings[i] || !rings[i - 1] || rings[i].distanceTo(rings[i - 1]) > 8; let from = 0;
  for (let i = 1; i <= rings.length; i++) if (end(i)) { for (let k = from; k < i; k++) { const t = (k - from) / (i - from - 1), sink = .75 + 2 * Math.max(0, 1 - t * 6, 1 - (1 - t) * 4) ** 2; v.fromArray(n, foot[k] * 3); for (let j = 0; j < 8; j++) { const o = (body + k * 8 + j) * 3; for (let m = 0; m < 3; m++) p[o + m] -= v.getComponent(m) * sink; } } from = i; }
  for (let i = 0; i < body; i++) for (let m = 0; m < 3; m++) p[i * 3 + m] += n[i * 3 + m] * a[i * 2 + 1] * .7;
  g.computeVertexNormals();
  var flesh = new THREE.ShaderMaterial({
    uniforms: { t: { value: 9 }, from: { value: ORIGIN.N }, c: { value: raw(INK) }, vent: { value: 0 }, atr: { value: 0 }, fast: { value: 1 } },
    // w: ventricle, atrium, vessel, coronary
    vertexShader: `uniform float vent,atr;attribute vec4 w;attribute vec2 a;varying vec3 n,e,p;varying vec4 k;varying vec2 b;void main(){k=w;b=a;p=position;vec3 q=position;vec3 cv=vec3(8.,-14.,2.),ca=vec3(-4.,26.,-10.);
      q=mix(q,cv+(q-cv)*vec3(.86,.93,.86),vent*w.x);q=mix(q,ca+(q-ca)*vec3(.88,.92,.88),atr*w.y);q+=normal*w.z*vent*.7;q.y+=vent*w.x*2.2;
      vec4 m=modelMatrix*vec4(q,1.);n=mat3(modelMatrix)*normal;e=cameraPosition-m.xyz;gl_Position=projectionMatrix*(viewMatrix*m);}`,
    // ruby glass, the same material family as the brain
    fragmentShader: STUDIO + `uniform float t,fast;uniform vec3 from,c;varying vec3 n,e,p;varying vec4 k;varying vec2 b;
      void main(){vec3 N=normalize(n),E=normalize(e),R=reflect(-E,N);float duct=k.w*(1.-k.z),tube=k.z,crease=max(0.,b.x),f=max(0.,1.-dot(N,E)),l=lit(N);
      vec3 col=vec3(.09,.006,.022)+vec3(.27,.016,.05)*(.2+.8*l)*(.5+.5*(1.-f))+vec3(.95,.2,.3)*pow(f,2.2)*.8+vec3(.5,.04,.12)*pow(max(0.,1.-f),4.)*.2;col*=1.-.4*crease;
      col+=mix(vec3(1.,.6,.6),WARM,.6)*softbox(R,.35)*.34+COOL*strip(R,.25)*(.06+.42*f)+vec3(.45,.5,1.)*pow(f,3.)*max(0.,dot(N,normalize(vec3(.62,.25,-.74))))*.8+vec3(.5,.06,.1)*duct*.25;
      float bore=k.w*tube;col=mix(col,vec3(.13,.012,.018)+vec3(.25,.03,.03)*l*(1.-bore),smoothstep(.3,.7,bore));
      float r=distance(p,from),front=t*fast*230.,q=(r-front)/(r>front?2.5:5.),live=(1.-smoothstep(.3,1.,t))*(1.-tube);
      col+=(mix(c*c,c,.35)*exp(-q*q)*.65+(c*.12+vec3(.5,.06,.09))*exp(-max(0.,front-r)/26.)*step(r,front)*.6)*live*(1.-.6*duct);gl_FragColor=vec4(col,1.);}`
  });
  const m = new THREE.Mesh(g, flesh); m.frustumCulled = false; heart.add(m); heart.scale.setScalar(1.12); heart.rotation.set(.05, .18, .04);
}
const bump = (t, a, b) => t < a || t > b ? 0 : Math.sin((t - a) / (b - a) * Math.PI);

/* ---------- blood cells and dust ---------- */
const cellsN = LITE ? 40 : 80, blood = (() => {
  const pts = [[0, .28], [.45, .34], [.95, .62], [1.35, .66], [1.62, .4], [1.7, 0], [1.62, -.4], [1.35, -.66], [.95, -.62], [.45, -.34], [0, -.28]].map(p => new THREE.Vector2(...p));
  const m = new THREE.InstancedMesh(new THREE.LatheGeometry(pts, LITE ? 14 : 32), new THREE.ShaderMaterial({
    vertexShader: `varying vec3 n,e;varying float z;void main(){vec4 m=instanceMatrix*vec4(position,1.);n=mat3(instanceMatrix)*normal;e=cameraPosition-m.xyz;m=viewMatrix*m;z=-m.z;gl_Position=projectionMatrix*m;}`,
    fragmentShader: STUDIO + `varying vec3 n,e;varying float z;void main(){vec3 N=normalize(n),E=normalize(e),R=reflect(-E,N);float f=max(0.,1.-abs(dot(N,E)));gl_FragColor=vec4((vec3(.44,.03,.045)*(.3+.95*lit(N))+vec3(.4,.035,.04)*f*f*f*.6+WARM*softbox(R,.45)*(.05+.2*f)+COOL*strip(R,.25)*.1*f)*(.7+.3*(1.-smoothstep(300.,820.,z)))*smoothstep(8.,40.,z),1.);}`
  }), cellsN); m.frustumCulled = false; scene.add(m); return m;
})();
const clear = p => { const v = T2.copy(cam.position).sub(hearth).normalize(), u = A2.copy(p).sub(hearth), z = u.dot(v); return 1 - clamp(z / 30, 0, 1) * clamp((115 - Math.sqrt(Math.max(0, u.lengthSq() - z * z))) / 30, 0, 1); };   // none drift in front of the heart, where they look like holes
let dust; const drops = Array.from({ length: cellsN }, () => ({ a: Math.random() * 6.28, r: 75 + Math.random() ** 1.5 * 190, y: Math.random() * 215 - 70, s: 1.5 + Math.random() * 2.6, v: .02 + Math.random() * .05, q: new THREE.Quaternion().random(), ax: new THREE.Vector3().randomDirection() }));
{
  const p = new Float32Array(2700), N = LITE ? 450 : 900; for (let i = 0; i < N; i++) new THREE.Vector3().randomDirection().multiplyScalar(260 + Math.random() * 1100).toArray(p, i * 3);
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(p, 3)); scene.add(dust = new THREE.Points(g, new THREE.PointsMaterial({ color: 0x8fa6c8, size: 3.2, transparent: true, opacity: .5, depthWrite: false })));
  // the room: warm on the heart's side, cool on the brain's, and a dark floor with a pool of light under each object
  var room = new THREE.Mesh(new THREE.SphereGeometry(2500, 96, 64), new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false, uniforms: { T: { value: 0 }, warm: { value: 1 }, ha: { value: v3() }, hb: { value: v3() }, y: { value: 0 }, a: { value: v3() }, b: { value: v3() }, s: { value: v3() } }, vertexShader: NOISE3 + `uniform float T;varying vec3 d,w;varying float smoke;float fbm(vec3 x){return .5*ns(x)+.25*ns(x*2.03+7.1)+.125*ns(x*4.12+21.5)+.06;}void main(){d=position/2500.;vec3 q=d*2.1+vec3(T*.02,0.,T*.013);smoke=fbm(q+fbm(q*1.7)*1.3);w=(modelMatrix*vec4(position,1.)).xyz;gl_Position=projectionMatrix*(viewMatrix*vec4(w,1.));}`,
    fragmentShader: `uniform float y,warm;uniform vec3 a,b,s,ha,hb;varying vec3 d,w;varying float smoke;float pool(vec2 q,vec3 c,float r){q=(q-c.xz)/r;return exp(-dot(q,q))*c.y;}
    void main(){vec3 r=normalize(w-cameraPosition);float h=1.-abs(r.y)*.75;vec3 c=(vec3(.06,.007,.014)*(1.-smoothstep(-.9,.75,d.x))+vec3(.01,.024,.058)*smoothstep(-.75,.9,d.x))*h;
    if(r.y<0.){float t=(y-cameraPosition.y)/r.y;vec2 q=cameraPosition.xz+r.xz*t;float k=exp(-t*.0011)*smoothstep(0.,.05,-r.y);c=mix(c,c*.35,k)+k*(vec3(.15,.016,.02)*pool(q,a,105.)+vec3(.045,.085,.16)*pool(q,b,115.)+vec3(.085,.095,.125)*pool(q,s,150.));}
    float sm=smoothstep(.36,.95,smoke),ga=pow(max(0.,dot(r,normalize(ha-cameraPosition))),7.)*a.y,gb=pow(max(0.,dot(r,normalize(hb-cameraPosition))),7.);ga*=(1.-.75*min(1.,gb*1.5))*warm;c=c*.8+(.35+.9*sm)*(vec3(.3,.045,.05)*ga+vec3(.05,.12,.3)*gb)+sm*vec3(.05,.055,.085);
    gl_FragColor=vec4(c+fract(sin(dot(gl_FragCoord.xy,vec2(12.9,78.2)))*43758.)*.008,1.);}` })); room.renderOrder = 3; scene.add(room);
}

/* ---------- the ECG, running through space from heart to brain ---------- */
const TRAVEL = 2.3, BUF = Math.round(TRAVEL * FS), buf = new Float32Array(BUF); let count = 0, flying = [];
const RP = 500; let road = null; const roadP = [], pinHome = {};
const ribbon = (() => {
  const g = new THREE.BufferGeometry(), a = n => new THREE.BufferAttribute(new Float32Array(RP * 2 * n), n).setUsage(THREE.DynamicDrawUsage); g.setAttribute("position", a(3)); g.setAttribute("other", a(3)); g.setAttribute("k", a(3));
  const ix = []; for (let i = 0; i < RP - 1; i++) ix.push(i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 1, i * 2 + 3, i * 2 + 2); g.setIndex(ix);
  const m = new THREE.Mesh(g, new THREE.ShaderMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, uniforms: { asp: { value: 1 }, on: { value: 1 } },
    vertexShader: `uniform float asp;attribute vec3 other,k;varying vec3 v;void main(){v=k;vec4 a=projectionMatrix*modelViewMatrix*vec4(position,1.),b=projectionMatrix*modelViewMatrix*vec4(other,1.);vec2 d=(b.xy/max(.1,b.w)-a.xy/max(.1,a.w))*vec2(asp,1.);d=length(d)>1e-6?normalize(d):vec2(1.,0.);vec2 n=vec2(-d.y,d.x)/vec2(asp,1.);a.xy+=n*k.x*min(2.2+2.6*k.z,a.w*(.007+.008*k.z));gl_Position=a;}`,
    fragmentShader: `uniform float on;varying vec3 v;void main(){float e=1.-abs(v.x);float core=smoothstep(.35,.8,e);vec3 c=mix(vec3(1.,.35,.42),vec3(.62,.84,1.),smoothstep(.0,.8,v.y));float fade=smoothstep(0.,.04,v.y)*smoothstep(1.,.985,v.y);gl_FragColor=vec4((c*pow(e,2.)*.35+mix(c,vec3(1.),.6)*core*.8)*fade*on*(.55+v.z),1.);}` }));
  m.frustumCulled = false; scene.add(m); return m;
})();
// Rhythm takes its own path: only the timing of each beat, to the auditory cortex
let wireR = null, beads = [];
const beadMat = c => new THREE.SpriteMaterial({ color: c, map: glow, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true });
const glow = (() => { const c = document.createElement("canvas"); c.width = c.height = 64; const g = c.getContext("2d", CPU), r = g.createRadialGradient(32, 32, 0, 32, 32, 32); r.addColorStop(0, "#fff"); r.addColorStop(.25, "#fffa"); r.addColorStop(1, "#fff0"); g.fillStyle = r; g.fillRect(0, 0, 64, 64); return new THREE.CanvasTexture(c); })();
dust.material.map = glow; dust.material.needsUpdate = true;
for (let i = 0; i < 12; i++) { const s = [new THREE.Sprite(beadMat("#ffffff")), new THREE.Sprite(beadMat("#ff5078"))]; s.forEach(x => { x.visible = false; scene.add(x); }); beads.push(s); }


/* ---------- matter: 396 blocks that rebuild into each chapter's object ---------- */
const NB = 396;
let FLOOR = -108; const stage = v3();
// A form is 396 blocks standing on `o`: where, how big, what colour, and how long each waits before it moves. `rest` is the same blocks lying as a flat grid.
function form(o, grid, more, block) {
  const F = { o, p: new Float32Array(NB * 3), s: new Float32Array(NB * 3), c: new Float32Array(NB * 3), d: new Float32Array(NB), live: 0, lift: 0, gloss: 0, small: .4, named: .5, ...more };
  for (let i = 0; i < NB; i++) { const [p, s, c, d = 0] = block(i) || [[0, 0, 0], [0, 0, 0], [0, 0, 0]]; F.p.set(p, i * 3); F.s.set(s, i * 3); F.c.set(c, i * 3); F.d[i] = d; }
  const [nx, nz] = grid, X = i => F.p[i * 3], Z = i => F.p[i * 3 + 2], ids = [...Array(NB).keys()], x0 = Math.min(...ids.map(X)), x1 = Math.max(...ids.map(X)), z0 = Math.min(...ids.map(Z)), z1 = Math.max(...ids.map(Z)), dx = (x1 - x0) / (nx - 1), dz = (z1 - z0) / (nz - 1), k = F.small;
  F.rest = { ...F, p: new Float32Array(NB * 3), s: new Float32Array(NB * 3), c: F.c.map(v => Math.min(v, .5) * 1.5) }; ids.sort((a, b) => X(a) - X(b));
  for (let x = 0; x < nx; x++) ids.slice(x * nz, x * nz + nz).sort((a, b) => Z(a) - Z(b)).forEach((i, z) => { F.rest.p.set([(x0 + x * dx) * k, 0, (z0 + z * dz) * k], i * 3); F.rest.s.set([dx * .88 * k, F.live ? 0 : .5, dz * .84 * k], i * 3); });
  return F;
}
const FORM = {
  wave: T => form(T ? v3(0, -96, 96) : v3(-40, -58, 112), [12, 33], { live: 1, tags: [["tagT", v3(0, 0, 46)], ["tagF", v3(44, 0, 0)]] }, i => [[(i % 12 - 5.5) * 6.4, 0, (16 - (i / 12 | 0)) * 2.3], [5.6, 1, 1.9], [0, 0, 0]]),
  test: () => {                                                     // one tower per training run, as tall as its score, and a bar at each row's average
    const N = Math.floor((NB - D.log.length) / D.log.reduce((n, r) => n + r.v.length, 0)), MID = (D.log.length - 1) / 2, STEP = 58 / MID, UP = 190, blocks = [], row = [], hue = (win, u) => (win ? [[.36, .04, .1], [.95, .22, .37]] : [[.12, .155, .225], [.44, .51, .62]]).reduce((a, b) => a.map((v, i) => v + (b[i] - v) * u));
    D.log.forEach((r, i) => {
      const v = [...r.v].sort((a, b) => b - a), x = (i - MID) * STEP, m = mean(v), z = j => (j - (v.length - 1) / 2) * 11.5, wait = .32 + i * .036;
      v.forEach((s, j) => { const h = s * UP / N; for (let k = 0; k < N; k++) blocks.push([[x, k * h, z(j)], [8.4, h - .35, 8.4], hue(i === WIN, (k / (N - 1)) ** 1.6), wait + k * .018]); });
      blocks.push([[x - 5.2, m * UP - .6, 0], [1, 1.2, v.length * 11.5 + 5], i === WIN ? [1, .75, .8] : [.95, .97, 1], wait + .2]);
      while (row.length < blocks.length) row.push(i);
    });
    return form(stage.clone(), [33, 12], { lift: .35, gloss: 1, small: .8, named: .85, row, tags: WIN < 0 ? [] : [["tagW", v3((WIN - MID) * STEP, Math.max(...D.log[WIN].v) * UP + 8, -23), "translate(-100%,-50%)"]] }, i => blocks[i]);
  }
};
let forms = {}, pair = [];
const matter = (() => {
  const g = new THREE.InstancedBufferGeometry(), b = new THREE.BoxGeometry(1, 1, 1).translate(0, .5, 0), twice = a => new THREE.BufferAttribute(Float32Array.from([...a.array, ...a.array]), 3), ix = b.index.array;
  g.setAttribute("position", twice(b.attributes.position)); g.setAttribute("normal", twice(b.attributes.normal)); g.instanceCount = NB;
  g.setIndex([...ix, ...Array.from(ix, (_, i) => ix[i - i % 3 + 2 - i % 3] + 24)]);      // a second box, upside down, is the reflection in the floor
  const at = {}; for (const [k, w] of [["p0", 3], ["s0", 3], ["c0", 3], ["p1", 3], ["s1", 3], ["c1", 3], ["d", 1], ["h", 2]]) g.setAttribute(k, at[k] = new THREE.InstancedBufferAttribute(new Float32Array(NB * w), w));
  const u = { t: { value: 9 }, f: { value: 0 }, pick: { value: -1 }, blue: { value: raw(SHAPE) }, live: { value: new THREE.Vector2() }, gloss: { value: new THREE.Vector2() }, lag: { value: 0 }, lift: { value: 0 }, o0: { value: v3() }, o1: { value: v3() } };
  const m = new THREE.Mesh(g, new THREE.ShaderMaterial({ transparent: true, uniforms: u,
    // h: a live form's height before and after the last beat, which ripples across its 12 moments
    vertexShader: `uniform float t,f,lag,lift;uniform vec2 live,gloss;uniform vec3 o0,o1;attribute vec3 p0,s0,c0,p1,s1,c1;attribute vec2 h;attribute float d;varying vec3 n,e,q,s,c;varying float v,x,y,a,on;
    void main(){float k=clamp((f-d)/(1.-lag),0.,1.);k*=k*(3.-2.*k);x=mod(float(gl_InstanceID),12.);v=mix(h.x,h.y,smoothstep(0.,.35,t-x*.045));on=mix(live.x,live.y,k);
    vec2 H=mix(vec2(1.),vec2(.5+v*34.),live);s=mix(s0*vec3(1.,H.x,1.),s1*vec3(1.,H.y,1.),k);c=mix(c0,c1,k);q=position;n=normal;
    vec3 P=mix(o0+p0,o1+p1,k)+position*s;P.y+=sin(k*3.1416)*distance(p0.xz,p1.xz)*lift;y=P.y-mix(o0.y,o1.y,k);a=1.;
    if(gl_VertexID>23){a=mix(gloss.x,gloss.y,k)*.34*exp(-y*.045);P.y-=2.*y;}if(a<.01||s.x<.01)P=vec3(1e6);e=cameraPosition-P;gl_Position=projectionMatrix*(viewMatrix*vec4(P,1.));}`,
    fragmentShader: STUDIO + `uniform vec3 blue;uniform float pick;varying vec3 n,e,q,s,c;varying float v,x,y,a,on;
    void main(){vec3 g=q-vec3(0.,.5,0.),N=normalize(n+sign(g)*(1.-smoothstep(0.,min(.7,s.z*.18),(.5-abs(g))*s))*(1.-abs(n))*.8),E=normalize(e),R=reflect(-E,N);float f=1.-max(0.,dot(N,E)),z=q.y*v;
    vec3 ramp=mix(mix(vec3(.07,.1,.27),vec3(.17,.24,.7),smoothstep(0.,.35,z)),mix(blue,vec3(1.),smoothstep(.6,1.,z)*.85),smoothstep(.2,.7,z))*(pick<0.?1.:mix(.6,1.5,1.-step(.5,abs(x-pick))))*(.52+.56*max(0.,N.y)+.25*max(0.,N.x)+.2*max(0.,N.z));
    vec3 satin=c*(.16+1.05*lit(N))*(.35+.65*smoothstep(0.,16.,y));
    gl_FragColor=vec4(mix(satin*1.1+vec3(.55,.62,.95)*pow(f,3.)*.4,ramp*(1.+.5*z*z),on)+mix(c,WARM,.5)*softbox(R,.6)*(.1+.3*f)+COOL*strip(R,.3)*(.06+.3*f)*(1.-.7*on),a);}`
  })); m.frustumCulled = false; m.renderOrder = -1; scene.add(m);
  return {
    m, u, beat(s) { for (let i = 0; i < NB; i++) { at.h.array[i * 2] = at.h.array[i * 2 + 1]; at.h.array[i * 2 + 1] = s[i]; } at.h.needsUpdate = true; },
    show(a, b) {
      if (pair[0] === a && pair[1] === b) return; pair = [a, b];
      for (const [k, F, n] of [["p0", a, "p"], ["s0", a, "s"], ["c0", a, "c"], ["p1", b, "p"], ["s1", b, "s"], ["c1", b, "c"], ["d", b, "d"]]) { at[k].array.set(F[n]); at[k].needsUpdate = true; }
      if (!b.rest) { const first = Math.min(...b.d); at.d.array.forEach((v, i) => at.d.array[i] = v - first); }   // leaving, nothing waits for the camera
      u.o0.value = a.o; u.o1.value = b.o; u.live.value.set(a.live, b.live); u.gloss.value.set(a.gloss, b.gloss); u.lag.value = Math.max(...at.d.array); u.lift.value = b.lift;
    }
  };
})();
function spotlight() {                                              // an open row keeps its towers lit and dims the others
  const F = forms.test, any = rows.some(d => d.open); F.full ||= F.c.slice();
  F.row.forEach((r, i) => { for (let j = i * 3; j < i * 3 + 3; j++) F.c[j] = F.full[j] * (any && !rows[r].open ? .3 : 1); });
  $("tagW").hidden = any && !rows[WIN]?.open; pair = [];             // an empty pair makes the next show() send the colours again
}
let flow = 0;                                                       // chapters passed so far, such as 3.4. It glides like the camera, because a phone reports scrolling in uneven steps
function morph(dt) {                                                // a chapter without a form lets its neighbour's blocks lie flat
  let j = CH.length - 1; while (j && CH[j].f <= 0) j--; const goal = j ? j - 1 + CH[j].f : 0; flow = calm || Math.abs(goal - flow) > 1 ? goal : flow + (goal - flow) * (1 - Math.exp(-dt * 9));
  const i = Math.ceil(flow), f = i ? flow - i + 1 : 1, b = forms[CH[i].k], a = i && f < 1 ? forms[CH[i - 1].k] : null;
  if (matter.m.visible = !trip && !!(b ? a || f > .02 : a && f < .98)) { matter.show(a || (f < 1 ? b.rest : pair[1] === b ? pair[0] : b.rest), b || a.rest); matter.u.f.value = f; matter.u.t.value = since; }
}

/* ---------- flat glowing strips, for the copper tracks and the diagram ---------- */
// val is a strip's own number, such as its colour, and ph is how far along it a point lies
const glowMat = frag => new THREE.ShaderMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, uniforms: { on: { value: 0 }, s: { value: 0 } }, vertexShader: "attribute float val,ph;varying float w,h;varying vec2 q;void main(){w=val;h=ph;q=uv;vec4 p=vec4(position,1.);\n#ifdef USE_INSTANCING\np=instanceMatrix*p;\n#endif\ngl_Position=projectionMatrix*(modelViewMatrix*p);}", fragmentShader: `uniform float on,s;varying float w,h;varying vec2 q;float sq(float x){return x*x;}void main(){${frag}}` });
function strands() {
  const pos = [], uv = [], val = [], ph = [], ix = [];
  return {
    quad(c, v, from, to) { const k = pos.length / 3; c.forEach((p, i) => { pos.push(...p); uv.push(0, i % 2 ? 0 : 1); val.push(v); ph.push(i < 2 ? from : to); }); ix.push(k, k + 1, k + 2, k + 1, k + 3, k + 2); },
    geometry() { const g = new THREE.BufferGeometry(); for (const [n, a, w] of [["position", pos, 3], ["uv", uv, 2], ["val", val, 1], ["ph", ph, 1]]) g.setAttribute(n, new THREE.Float32BufferAttribute(a, w)); g.setIndex(ix); return g; }
  };
}

/* ---------- the chip the brain has to fit on ---------- */
const chip = new THREE.Group(); {
  const solid = (c, shine) => new THREE.ShaderMaterial({ uniforms: { c: { value: raw(c) }, s: { value: shine } }, vertexShader: `varying vec3 n,e,p;varying vec2 q;void main(){vec4 a=vec4(position,1.);q=uv;\n#ifdef USE_INSTANCING\na=instanceMatrix*a;\n#endif\np=a.xyz;vec4 m=modelMatrix*a;n=mat3(modelMatrix)*normal;e=cameraPosition-m.xyz;gl_Position=projectionMatrix*(viewMatrix*m);}`,
    // metal under the studio light, with the brain's glow reflected in the lid
    fragmentShader: STUDIO + `uniform vec3 c;uniform float s;varying vec3 n,e,p;varying vec2 q;void main(){vec3 N=normalize(n),E=normalize(e),R=reflect(-E,N);float f=pow(max(0.,1.-dot(N,E)),4.),edge=smoothstep(.0,.05,min(min(q.x,1.-q.x),min(q.y,1.-q.y)));vec2 u=p.xz-vec2(16.,0.),w=p.xz-vec2(-6.,6.);
      vec3 k=c*(.1+.5*lit(N))+c*s*(1.5*softbox(R,1.2)+.8*strip(R,.4))+mix(c,COOL,.6)*f*.7*s+c*.55*s*(1.-edge);k+=s*N.y*(vec3(.28,.2,.75)*exp(-dot(u,u)/900.)*.55+vec3(.05,.3,.6)*exp(-dot(w,w)/500.)*.35);gl_FragColor=vec4(k,1.);}` });
  const box = (w, h, d, x, y, z, m) => { const b = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m); b.position.set(x, y, z); chip.add(b); return b; };
  const board = solid("#101a2e", .25), can = solid("#5b6475", .9), gold = solid("#a87a2e", .8);
  box(104, 3, 74, 0, 0, 0, board); box(60, 5, 54, 14, 4, 0, can); box(56, .4, 50, 14, 6.7, 0, solid("#4a5262", .9));
  const pads = new THREE.InstancedMesh(new THREE.BoxGeometry(3, 3.6, 5), gold, 44), M = new THREE.Matrix4(); for (let i = 0; i < 44; i++) pads.setMatrixAt(i, M.makeTranslation(-49 + (i % 22) * 4.67, 0, i < 22 ? 36 : -36)); chip.add(pads);
  for (let i = 0; i < 5; i++) { box(1.6, .6, 44, -46 + i * 6, 1.8, 0, gold); if (i < 4) box(6, .6, 1.6, -43 + i * 6, 1.8, i % 2 ? 21.5 : -21.5, gold); }
  chip.visible = false; scene.add(chip);
  // copper tracks spreading from the pins, with a pulse running along each
  let seed = 5; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647, S = strands();
  const track = pts => { let far = 0; const s = rnd(); for (let i = 1; i < pts.length; i++) { const [ax, az] = pts[i - 1], [bx, bz] = pts[i], l = Math.hypot(bx - ax, bz - az), nx = (az - bz) / l * .75, nz = (bx - ax) / l * .75; S.quad([[ax + nx, 0, az + nz], [ax - nx, 0, az - nz], [bx + nx, 0, bz + nz], [bx - nx, 0, bz - nz]], s, far, far += l); } };
  for (const m of [1, -1]) {
    for (let i = 0; i < 22; i++) { const x = -49 + i * 4.67, o = i - 10.5, a = 14 + Math.abs(o) * 3.2, dx = o * 7; track([[x, m * 38], [x, m * (38 + a)], [x + dx, m * (38 + a + Math.abs(dx))], [x + dx, m * 420]]); }
    for (let i = 0; i < 12; i++) { const z = (i - 5.5) * 5.4, o = i - 5.5, a = 12 + Math.abs(o) * 4, dz = o * 8; track([[m * 53, z], [m * (53 + a), z], [m * (53 + a + Math.abs(dz)), z + dz], [m * 440, z + dz]]); }
  }
  var copper = glowMat("float e=1.-pow(abs(q.y-.5)*2.,4.),p=fract(h*.011-s+w);gl_FragColor=vec4((vec3(.13,.084,.04)+mix(vec3(.25,.6,1.),vec3(1.,.35,.5),step(.6,fract(w*7.3)))*pow(p,22.)*1.5)*e*exp(-h*.0085)*on,1.);");
  const m = new THREE.Mesh(S.geometry(), copper); m.position.y = -1.6; m.frustumCulled = false; chip.add(m);
}

/* ---------- the network unfolded: the same neurons and connections, laid out in layers, with one beat going in ---------- */
// Everything is placed by (along, across): along follows the signal and across spreads a layer. Wide screens read left to right, tall ones top to bottom.
const flat = new THREE.Group(), NEXT = "NVS"; scene.add(flat); flat.visible = false;
let unfolded = false, settled = false, open01 = 0, fed = 0, answered = false, onPaper = null, paper = null;
{
  const g = new THREE.PlaneGeometry(4.3, 4.3), a = n => new THREE.InstancedBufferAttribute(new Float32Array(NB), n); g.setAttribute("val", a(1)); g.setAttribute("ph", a(1));
  var tiles = new THREE.InstancedMesh(g, glowMat("vec2 e=abs(q-.5)*2.;float box=1.-smoothstep(.8,1.,max(e.x,e.y)),l=smoothstep(h,h+.12,s);vec3 c=mix(vec3(.04,.07,.17),mix(vec3(.12,.3,.95),vec3(.75,.93,1.),smoothstep(.35,1.,w)),smoothstep(.02,.4,w)*l);gl_FragColor=vec4(c*box*on*(1.+.5*exp(-sq((s-h-.06)/.08))),1.);"), 192);   // the lowest 16 of 33 frequencies
  var trace = new THREE.Mesh(new THREE.BufferGeometry(), glowMat("float e=1.-pow(abs(q.y-.5)*2.,2.),l=smoothstep(h,h+.02,s),tip=exp(-sq((s-h)/.03));gl_FragColor=vec4((vec3(.8,.86,.95)+vec3(1.)*tip*1.6)*l*e*on,1.);"));
  var feeds = new THREE.Mesh(new THREE.BufferGeometry(), glowMat("float e=1.-pow(abs(q.y-.5)*2.,2.),p=exp(-sq((h-s)/.12));gl_FragColor=vec4(mix(vec3(.2,.55,1.),vec3(1.,.25,.42),w)*(.16+1.3*p)*e*on,1.);"));
  for (const m of [tiles, trace, feeds]) { m.frustumCulled = false; flat.add(m); }
}
const LABELS = ["Normal", "Early beat", "Ventricular", "One heartbeat", "Spectrogram", "Shape", "Patterns", "Rhythm", "Combining", "R-R intervals"].map((t, i) => { const b = document.createElement("span"); b.className = "tag hud net" + (i < 3 ? " ans" : ""); b.innerHTML = `<b>${t}</b><small></small>`; b.hidden = true; if (i < 3) b.style.color = CLS["NSV"[i]]; document.body.insertBefore(b, document.querySelector("main")); return { b, p: v3() }; });
function arrange(T) {                                               // where every neuron, connection and input sits in the diagram
  const P = (u, v, z = 0) => T ? v3(-v, -u, z) : v3(u, v, z), row = (n, i, h) => ((n - 1) / 2 - i) * h, two = i => i & 1 ? 9 : -9, IN = T ? -100 : -122, OUT = T ? 84 : 46;
  for (let i = 0; i < 123; i++) FLAT[i].copy(brain.worldToLocal((i < 16 ? P(-46, row(16, i, 8.4) - 14) : i < 48 ? P(8, row(16, i - 16 >> 1, 7.2) - 23, two(i)) : i < 56 ? P(8, row(4, i - 48 >> 1, 7.2) + 63, two(i)) : i < 120 ? P(66, row(16, i - 56 >> 2, 10), ((i - 56 & 3) - 1.5) * 13) : P(122, (121 - i) * OUT)).add(home)));
  const a = fibreG.attributes, d = v3(); let k = 0;
  links.forEach(([s, z]) => { d.copy(FLAT[z]).sub(FLAT[s]); for (let i = 0; i <= SEG; i++) for (let j = 0; j < 2; j++, k++) { a.pos2.setXYZ(k, FLAT[s].x + d.x * i / SEG, FLAT[s].y + d.y * i / SEG, FLAT[s].z + d.z * i / SEG); a.tan2.setXYZ(k, d.x, d.y, d.z); } }); a.pos2.needsUpdate = a.tan2.needsUpdate = true;
  flat.position.copy(home); paper = { trace: P(IN, T ? 56 : 48).add(v3(T ? 4 : 0, 0, 0)), w: 56, h: 46 }; const pic = P(IN, T ? -46 : -36), beatGap = T ? v3(-96, 48, 0) : v3(-56, 86, 0), M = new THREE.Matrix4();
  for (let i = 0; i < 192; i++) { const t = i % 12, f = i / 12 | 0; tiles.setMatrixAt(i, M.makeTranslation(pic.x + (t - 5.5) * 4.7, pic.y + (f - 7.5) * 4.7, 0)); tiles.geometry.attributes.ph.array[i] = t / 12 * .8 + .1; } tiles.instanceMatrix.needsUpdate = tiles.geometry.attributes.ph.needsUpdate = true;
  const S = strands(), curve = (a, b, c, hue) => { const q = new THREE.QuadraticBezierCurve3(a, b, c), n = 20, at = i => { const p = q.getPoint(i / n), t = q.getTangent(i / n); return [[p.x - t.y * .5, p.y + t.x * .5, 0], [p.x + t.y * .5, p.y - t.x * .5, 0]]; }; for (let i = 0; i < n; i++) S.quad([...at(i), ...at(i + 1)], hue, i / n, (i + 1) / n); };
  for (let i = 0; i < 16; i++) { const v = row(16, i, 8.4) - 14, from = T ? v3(pic.x + row(16, i, -3.6), pic.y - 40, 0) : v3(pic.x + 31, pic.y + row(16, i, 4.7), 0), to = P(-50, v); curve(from, T ? v3(from.x, (from.y + to.y) / 2, 0) : v3((from.x + to.x) / 2, from.y, 0), to, 0); }
  for (let i = 0; i < 4; i++) { const to = P(4, row(4, i, 7.2) + 63), from = T ? v3(beatGap.x - 6 + i * 4, beatGap.y - 7, 0) : v3(beatGap.x + 17, beatGap.y + 3 - i * 2, 0); curve(from, T ? v3(from.x, (from.y + to.y) / 2, 0) : v3((from.x + to.x) / 2, from.y, 0), to, 1); }
  for (const [x, y, w, h] of [[0, 0, 26, 1.1], [-13, 0, 1.1, 9], [13, 0, 1.1, 9]]) for (let i = 0; i < 4; i++) S.quad([[-1, 1], [-1, -1], [1, 1], [1, -1]].map(([a, b]) => [beatGap.x + x + a * w / 2, beatGap.y + y + b * h / 2, 0]), 1, 0, 0);   // the gap between two beats, which is what the rhythm neurons get. Drawn four times over to stand out
  feeds.geometry.dispose(); feeds.geometry = S.geometry();
  [P(122, OUT), P(122, 0), P(122, -OUT), paper.trace.clone().add(v3(T ? -4 : 0, 34, 0)), T ? pic.clone().add(v3(8, 42, 0)) : pic.clone().add(v3(0, -45, 0)), P(-46, -88), P(8, -88), P(8, 86), P(66, -88), beatGap.clone().add(v3(0, T ? 6 : -6, 0))].forEach((p, i) => LABELS[i].p.copy(p).add(home)); onPaper = null;
}
function draw1() {                                                  // the beat being read: its trace and its spectrogram
  if (onPaper === beat) return; onPaper = beat; const x = source.x.subarray(beat.at - 125, beat.at + 125), hi = Math.max(...x), lo = Math.min(...x), { trace: o, w, h } = paper, S = strands(), X = i => o.x + (i / 249 - .5) * w, Y = i => o.y + ((x[i] - lo) / (hi - lo) - .5) * h;
  const side = i => { const a = Math.max(0, i - 1), b = Math.min(249, i + 1), dx = X(b) - X(a), dy = Y(b) - Y(a), l = Math.hypot(dx, dy); return [[X(i) - dy / l * .95, Y(i) + dx / l * .95, 0], [X(i) + dy / l * .95, Y(i) - dx / l * .95, 0]]; };
  for (let i = 0; i < 249; i++) S.quad([...side(i), ...side(i + 1)], 0, i / 249, (i + 1) / 249); trace.geometry.dispose(); trace.geometry = S.geometry();
  const v = tiles.geometry.attributes.val; for (let i = 0; i < 192; i++) v.array[i] = out.spec[i]; v.needsUpdate = true; LABELS[3].b.lastChild.textContent = `${layoutTall || W < 1050 ? "Experts:" : "Experts say"} ${SAY[beat.label]}`;
}
const show = ([s, b]) => { source = s; beat = b; out = result(b); since = -.9; answered = false; wire(); matter.beat(out.spec); live(); }, whole = strips.flatMap(s => s.beats.filter(b => b.at > 125 && b.at < LEN - 125).map(b => [s, b]));
const feed = () => { const c = NEXT[fed++ % 3]; show(rand(whole.filter(([, b]) => b.label === c))); };   // send the next beat in. The kinds take turns, and the beat is picked at random, right or wrong
const turning = R && whole.map(x => { const at = e => NET.call(rP.slice((e * TOTAL + x[1].id) * 3, (e * TOTAL + x[1].id) * 3 + 3)) !== x[1].label; let n = 0; for (let e = 1; e <= R.epochs; e++) n += at(e) !== at(e - 1); return { x, n, ok: at(0) && !at(R.epochs) }; }).filter(o => o.ok).sort((a, b) => b.n - a.n), turns = c => turning.filter(o => o.x[1].label === c).slice(0, 3).map(o => o.x);   // beats the network gets wrong at first and right at the end, those that change most first, for the replay in the diagram
function unfold(on) {
  if (on === unfolded) return; unfolded = on; const b = $("unfold"); b.textContent = on ? "Fold it back" : "Unfold network"; b.setAttribute("aria-pressed", on); settled = false; if (on) { fed = 0; onPaper = null; feed(); since = -2; } else since = Math.max(since, 0);
}
function unfolding(dt) {
  open01 = calm ? +unfolded : clamp(open01 + (unfolded ? dt / 1.7 : -dt / 1.1), 0, 1); mo = ease(open01); fibre.uniforms.mo.value = mo; shell.forEach(m => m.visible = mo < .6); flat.visible = mo > .5;
  if (unfolded && !replayTimer && since > 3.6) feed(); if (since > .95) answered = true;
  if (flat.visible) { draw1(); const o = ease(clamp(mo * 2 - 1, 0, 1)); for (const m of [tiles, trace, feeds]) m.material.uniforms.on.value = o; trace.material.uniforms.s.value = clamp((since + .9) / .5, 0, 1) * 1.05; tiles.material.uniforms.s.value = clamp((since + .5) / .4, 0, 1) * 1.2; feeds.material.uniforms.s.value = (since + .3) / .3; }
}
function label() {
  if (!small() || performance.now() - moved > 140) settled = mo > .66 || settled;   // on a phone, the labels wait for the page to finish moving the panel out of the way
  const o = settled ? ease(clamp(mo * 12 - 11, 0, 1)) : 0, roomy = screen(LABELS[1].p)[1] - screen(LABELS[0].p)[1] > 78, best = "NSV".indexOf(out.call), T = layoutTall;
  LABELS.forEach(({ b, p }, i) => {
    if (b.hidden = !o || (sel >= 0 && (T || i > 2)) || (H < 500 && !T && i > 4 && i !== 7)) return; if (i < 3) { b.classList.toggle("top", answered && i === best); b.lastChild.textContent = answered ? Math.round(out.P[i] * 100) + "%" : ""; b.dataset.why = roomy && i && out.P[0] >= out.P[i] ? `Normal is\nunder ${$("floor0").textContent}` : ""; }
    const [x, y] = screen(p), w = b.offsetWidth, h = b.offsetHeight, right = i < 3 || (T && i > 4 && i !== 7 && i < 9), put = (x, y) => b.style.transform = `translate(${clamp(x, 4, W - w - 4)}px,${y}px)`; b.style.opacity = o;
    i < 3 && T ? put(x - w / 2, y + 12) : right ? put(x + (i < 3 ? 18 : 0), y - h / 2) : i === 7 && T ? put(x - w, y - h / 2) : put(x - w / 2, i === 3 || i === 7 || T ? y - h : y);
  });
}

const world = p => brain.localToWorld(p.clone());
let layoutTall = null; const DEST = {}, home = v3(), hearth = v3();
function layout() {
  if (layoutTall === tall()) return; layoutTall = tall(); const T = layoutTall;
  if (T) { hearth.set(-8, -165, 0); home.set(8, 82, 0); stage.set(170, FLOOR = -258, 120); } else { hearth.set(-205, -14, 0); home.set(112, 4, 0); stage.set(270, FLOOR = -108, 190); }
  room.material.uniforms.y.value = FLOOR; room.material.uniforms.warm.value = T ? .35 : 1; room.material.uniforms.ha.value.copy(hearth).add(v3(0, 34, -160)); room.material.uniforms.hb.value.copy(home).add(v3(0, 26, -160)); forms = Object.fromEntries(Object.entries(FORM).map(([k, f]) => [k, f(T)])); spotlight();
  heart.position.copy(hearth); brainAt.position.copy(home); brainAt.scale.setScalar(1); scene.updateMatrixWorld(true);
  const occ = world(at(6, -103, 4)), aud = world(at(66, -20, 6)), h = hearth, b = home;
  road = new THREE.CatmullRomCurve3(T ? [v3(h.x + 30, h.y + 6, 46), v3(52, -88, 80), v3(-22, -40, 92), v3(-84, 2, 50), occ] : [v3(h.x + 46, h.y - 14, 38), v3(-108, -56, 104), v3(-34, -8, 126), v3(-12, 10, 62), occ], false, "centripetal");
  for (let i = 0; i < RP; i++) roadP[i] = road.getPointAt(i / (RP - 1));
  const j = road.getPointAt(.6), pts = new THREE.CatmullRomCurve3([j, j.clone().lerp(aud, .45).add(v3(0, T ? 0 : -16, 34)), aud]); if (wireR) { scene.remove(wireR); wireR.geometry.dispose(); }
  const tubeG = new THREE.TubeGeometry(pts, 60, .4, 6), tubeC = []; for (let i = 0; i <= 60; i++) for (let j = 0; j <= 6; j++) { const k = ease(clamp(i / 13, 0, 1)) * ease(clamp((60 - i) / 15, 0, 1)); tubeC.push(k, k, k); } tubeG.setAttribute("color", new THREE.Float32BufferAttribute(tubeC, 3));
  wireR = new THREE.Mesh(tubeG, new THREE.MeshBasicMaterial({ vertexColors: true, color: raw("#7a2438"), transparent: true, opacity: .75, blending: THREE.AdditiveBlending, depthWrite: false })); wireR.path = pts; scene.add(wireR);
  chip.position.copy(b).add(v3(0, -48, 0)); arrange(T);
  const mid = T ? v3(0, -42, 0) : v3(-48, -2, 0), wide = { t: mid, yaw: .06, pitch: .1, d: T ? 760 : 610 };
  Object.assign(DEST, {
    home: wide, heart: { t: h.clone().add(v3(4, 12, 0)), yaw: .3, pitch: .08, d: 300 }, clean: { t: road.getPointAt(.42).add(v3(0, 4, 0)), yaw: .85, pitch: .14, d: 170 },
    wave: { t: forms.wave.o.clone().add(v3(0, 12, 0)), yaw: .95, pitch: .5, d: T ? 190 : 185 },
    see: { t: occ.clone().lerp(b, .35), yaw: -.8, pitch: .16, d: 275 }, hear: { t: aud.clone().lerp(b, .4), yaw: .36, pitch: .04, d: 265 },
    decide: { t: b.clone().add(v3(16, 6, 0)), yaw: 1.02, pitch: .34, d: 330 }, learn: { t: b.clone(), yaw: .12, pitch: .3, d: 370 },
    test: { t: stage.clone().add(v3(T ? 0 : 16, 26, 0)), yaw: -.5, pitch: .42, d: T ? 226 : 318, fit: 1.6, turn: .2, lead: 1.8 }, chip: { t: b.clone().add(v3(0, -20, 0)), yaw: .55, pitch: .42, d: 285 }, next: { t: b.clone(), yaw: .95, pitch: .1, d: 330, turn: -.9 }, papers: { ...wide, yaw: .5, d: wide.d * 1.1 }, end: wide });
}

/* ---------- chapters: scrolling is the only navigation ---------- */
const CH = [...document.querySelectorAll(".ch")].map(el => ({ el, k: el.id, n: el.dataset.n, top: 0, h: 1, f: 0, w: 0 })), W8 = {}, SOFT = { next: .74, papers: .87, clean: .1 }, SIDE = new Set(["heart", "clean", "wave", "see", "hear", "decide", "learn", "test", "chip"]);
let finale = { s: 1, up: .17 }, S = 0, VH = 1, moved = 0, mark = 0, chimed = 0, leap = null; const rung = {};
const measure = () => { VH = innerHeight; for (const c of CH) { c.top = c.el.offsetTop; c.h = c.el.offsetHeight; c.x = c.el.querySelector(".txt,.title").getBoundingClientRect().left; }
  const f = (document.querySelector("#end h2").getBoundingClientRect().top + scrollY - document.documentElement.scrollHeight) / VH + 1, h = .43 / Math.max(1, 1.62 * H / W), s = small() || f < .25 ? 1 : clamp((f - .05) / h, .5, 1);   // on a short window the heart and brain shrink and rise to clear the last heading
  finale = { s, up: small() || f < .25 ? .17 : .485 - Math.min(.315, f - .02 - h * s / 2) }; scrolled(); mark = S; chimed = performance.now(); };   // a new layout moves the page, and that is not scrolling
const scrolled = () => { S = scrollY; moved = performance.now(); };
addEventListener("scroll", scrolled, { passive: true }); for (const e of ["scrollend", "wheel", "touchstart"]) addEventListener(e, () => { leap = null; }, { passive: true }); new ResizeObserver(measure).observe(document.querySelector("main"));
$("line").innerHTML = CH.map(c => `<a href="#${c.k}"><span>${c.n}</span></a>`).join("");
const landing = c => c.k === "home" ? 0 : c.k === "end" ? 1e7 : c.k === "trip" ? c.top + VH * .1 : small() ? c.top + VH * .5 : c.el.querySelector("h2").getBoundingClientRect().top + scrollY - VH * .18;   // every title lands at the same height. A phone leaves room for the object above the text
const go = (k, jump) => { const c = CH.find(c => c.k === k); if (!c) return; if (!jump && !calm) leap = { k, until: performance.now() + 1600 }; scrollTo({ top: landing(c), behavior: jump ? "instant" : calm ? "auto" : "smooth" }); };
addEventListener("pointerdown", e => document.body.classList.toggle("held", !!e.target.closest?.("main"))); addEventListener("pointermove", e => { if (!e.buttons) document.body.classList.remove("held"); }); for (const e of ["pointerup", "pointercancel"]) addEventListener(e, () => document.body.classList.remove("held"));   // while text is being selected, the sidebar stays shut and the selection can run past the text's edge
$("line").onclick = e => { const a = e.target.closest("a"); if (a) { e.preventDefault(); go(a.hash.slice(1)); } };
$("top").onclick = () => go("home");
function follow() {                                                 // how far each chapter has taken over from the one before
  let now = 0; CH.forEach((c, i) => { c.f = i ? ease(clamp((S - c.top + VH * .7) / (VH * .8), 0, 1)) : 1; if (c.f > .5) now = i; });
  CH.forEach((c, i) => { W8[c.k] = c.w = c.f * (1 - (CH[i + 1]?.f ?? 0)); });
  const k = CH[now].k; if (k !== place && !trip) { enter(k); arrive(now); } dial(); resolve();
  $("line").style.setProperty("--p", S / Math.max(1, document.documentElement.scrollHeight - innerHeight));
  $("sound").classList.toggle("away", small() && (k === "home" ? S > VH * .45 : k !== "end"));   // on a phone, it shows only on the opening view and beside "Ride a beat", because in between it would cover the text
  $("scrim").style.opacity = trip || small() ? 0 : CH.reduce((a, c) => a + (SIDE.has(c.k) ? c.w : 0), 0).toFixed(3);
  $("dim").style.opacity = trip ? 0 : CH.reduce((a, c) => a + c.w * (SOFT[c.k] || 0), 0).toFixed(3);
}
const PINS = [["heart", "The heart", "sends the beat", "#ff8c9c", () => heart.localToWorld(v3(20, 74, 0))], ["see", "Sight", "in the visual cortex", SHAPE, () => world(at(20, -98, 34))], ["hear", "Hearing", "in the auditory cortex", RHYTHM, () => world(at(66, -8, -14))],
  ["decide", "Decision", "in the prefrontal cortex", INK, () => world(at(26, 66, 22))], ["learn", "Learning", "how it got here", BOTH, () => world(at(10, -10, 88))]].map(([k, n, s, c, p]) => { const b = document.createElement("button"); b.className = "pin off"; b.style.color = c; b.innerHTML = `${n}<small>${s}</small>`; b.onclick = () => go(k); $("pins").append(b); return { k, b, p }; });
function enter(k) {
  const was = place; place = k; stopReplay(); unmeet(); unfold(false); shift = 0;
  if (cut.shape || cut.rhythm) { cut.shape = cut.rhythm = false; lesion("shape", true); lesion("rhythm", true); }
  if (k === "hear") { $("shift").value = 0; } if (k === "chip") round(); else if (was === "chip") NET.quantize(32);
  if (k === "learn" && R) setEpoch(R.epochs); out = result(beat); wire(); live(); [...$("line").children].forEach((a, i) => a.setAttribute("aria-current", CH[i].k === k));
}

/* ---------- chapter: cleaning ---------- */
const sheet = (c) => { const w = c.clientWidth, h = c.clientHeight, d = Math.min(2, devicePixelRatio); if (c.width !== Math.round(w * d)) { c.width = Math.round(w * d); c.height = h * d; } const g = c.getContext("2d", CPU); g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h); return [g, w, h]; };
const stroke = (g, n, X, Y, col, w = 1.6) => { g.strokeStyle = col; g.lineWidth = w; g.lineJoin = "round"; g.beginPath(); for (let i = 0; i < n; i++) g.lineTo(X(i), Y(i)); g.stroke(); };
const i16 = s => Float32Array.from(new Int16Array(bytes(s).buffer), v => v / 2000), RAW = i16(NOISE.raw), CLEAN = i16(NOISE.clean), rawMid = RAW.reduce((a, b) => a + b) / RAW.length;
function drawNoise() {
  const [g, w, h] = sheet($("noise")), x = $("wipe").value * w, n = RAW.length, X = i => i / (n - 1) * w, Y = v => h * .52 - v * h * .21;
  g.save(); g.beginPath(); g.rect(0, 0, x, h); g.clip(); stroke(g, n, X, i => Y(CLEAN[i]), SHAPE, 1.8); g.restore();
  g.save(); g.beginPath(); g.rect(x, 0, w - x, h); g.clip(); stroke(g, n, X, i => Y(RAW[i] - rawMid), "#a3adbb"); g.restore();
  g.fillStyle = "#fff"; g.fillRect(x - 1, 0, 2, h); g.font = "500 14px Geist"; g.textBaseline = "bottom"; if (x > 70) { g.textAlign = "left"; g.fillStyle = SHAPE; g.fillText("Filtered", 0, h); } if (x < w - 45) { g.textAlign = "right"; g.fillStyle = "#c3ccd8"; g.fillText("Raw", w, h); }
}
$("wipe").oninput = drawNoise;

/* ---------- chapter: Fourier ---------- */
let source = strip;
function drawSlice() {
  const [g, w, h] = sheet($("slice")), t = +$("hop").value, x = source.x.subarray(beat.at - 125, beat.at + 125), hi = Math.max(...x), lo = Math.min(...x), top = h * .56, X = i => i / 249 * w, Y = i => 6 + (hi - x[i]) / (hi - lo) * (top - 16);
  g.fillStyle = "#45b8ff30"; g.fillRect(X(t * 16), 0, X(64), top); stroke(g, 250, X, Y, "#7f8a9a"); g.save(); g.beginPath(); g.rect(X(t * 16), 0, X(64), top); g.clip(); stroke(g, 250, X, Y, "#fff", 2.2); g.restore();
  const b = w / 33; let best = 1; for (let f = 0; f < 33; f++) { const v = out.spec[f * 12 + t]; if (f && v > out.spec[best * 12 + t]) best = f; g.fillStyle = `rgb(${mix(hex("#2b3a86"), v > .6 ? hex("#dff3ff") : SHc, Math.min(1, v * 1.3)).map(Math.round)})`; const q = 2 + v * (h - top - 28); g.fillRect(f * b + 1, h - 20 - q, b - 2, q); }
  g.fillStyle = C("soft"); g.font = "500 13px Geist"; g.textBaseline = "bottom"; g.textAlign = "left"; g.fillText("0 Hz", 0, h); g.textAlign = "right"; g.fillText("180 Hz", w, h);
  $("hopText").textContent = `Slice ${t + 1} of 12, from ${(t * 16 / 360).toFixed(2)} to ${((t * 16 + 64) / 360).toFixed(2)} seconds. Above, the slice. Below, its frequencies.`; matter.u.pick.value = place === "wave" ? t : -1;
}
$("hop").oninput = drawSlice;

/* ---------- chapters: sight, hearing, decision ---------- */
const tally = (() => { const memo = {}; return () => memo[!!cut.shape + "" + !!cut.rhythm] ??= ["S", "V"].map(c => { let h = 0, n = 0; for (const s of strips) for (const b of s.beats) if (b.label === c) { n++; h += run(b.spec, b.t, cut).call === c; } return [c, h, n]; }); })();
function lesion(k, quiet) {
  const N = k === "shape" ? "Shape" : "Rhythm", b = $("cut" + N); b.textContent = cut[k] ? `Restore ${k}` : `Cut ${k}`; b.setAttribute("aria-pressed", !!cut[k]);
  $("lost" + N).innerHTML = tally().map(([c, h, n]) => `<div style="color:${CLS[c]}"><b style="color:inherit">${h} of ${n}</b><span>${SAY[c]} beats found</span></div>`).join(""); if (!quiet) { out = result(beat); since = 0; wire(); live(); }
}
for (const [id, k] of [["cutShape", "shape"], ["cutRhythm", "rhythm"]]) $(id).onclick = () => { cut[k] = !cut[k]; if (cut[k]) tick("cut"); lesion(k); };
$("maps").innerHTML = Array.from({ length: 16 }, () => `<canvas class="map" width="12" height="12" style="height:38px"></canvas>`).join(""); $("spec").width = $("spec").height = 12;
$("shift").oninput = e => { shift = +e.target.value; out = move(); since = Math.min(since, .25); wire(); };
document.querySelectorAll(".floor").forEach(e => e.textContent = Math.round((1 - D.threshold) * 100) + "%");
$("meet").onclick = () => { let m = 16; for (let i = 16; i < 120; i++) if (out.act[i] > out.act[m]) m = i; meet(m); };

/* ---------- chapter: learning ---------- */
function stopReplay() { clearInterval(replayTimer); replayTimer = 0; }   // while a replay runs, no new beat leaves the heart or reaches the brain
function setEpoch(e) {
  epoch = e; const p = R.prune[e], h = R.hits[e]; $("epoch").value = e; $("epochText").textContent = e ? `After pass ${e} of ${R.epochs} through the data` : "Before training";
  $("pruned").innerHTML = `<div><b>${p[0].toLocaleString()}</b><span>working connections of 2,048 between pattern and combining neurons</span></div><div><b>${h.N + h.S + h.V} of ${TOTAL}</b><span>beats named correctly</span></div>`;
  out = result(beat); since = Math.min(since, .5); wire();
}
if (R) {
  $("epoch").max = R.epochs; $("epoch").oninput = e => { stopReplay(); setEpoch(+e.target.value); replayTimer = setTimeout(stopReplay, 1500); };
  $("replay").onclick = () => { stopReplay(); epoch = 0; if (unfolded && turning.length) show(rand(["N", "S", "V"].flatMap(turns))); setEpoch(0); replayTimer = setInterval(() => { if (epoch < R.epochs) { setEpoch(epoch + 1); if (!document.hidden) tick("prune"); } else stopReplay(); }, 620); };
}
function drawFocal() {
  const [g, w, h] = sheet($("focal")), y = +$("gamma").value, X = p => p * w, Y = l => h - 20 - Math.min(l, 4) / 4 * (h - 26), N = 90, p = i => .015 + i / N * .985;
  stroke(g, N, i => X(p(i)), i => Y(-Math.log(p(i))), "#667080", 1.6); stroke(g, N, i => X(p(i)), i => Y(-((1 - p(i)) ** y) * Math.log(p(i))), INK, 2.4);
  g.fillStyle = C("soft"); g.font = "500 13px Geist"; g.textBaseline = "bottom"; g.textAlign = "left"; g.fillText("Badly wrong", 0, h); g.textAlign = "right"; g.fillText("Sure and right", w, h);
  const q = 1 / .05 ** y; $("gammaText").textContent = `Focusing strength γ = ${y.toFixed(1)}. ${y ? `A beat it is already 95% sure of now counts ${q < 10 ? q.toFixed(1) : Math.round(q).toLocaleString()} times less.` : "Every beat counts in full, which is ordinary cross-entropy, in gray."}${y === 2 ? " This is the setting I use." : ""}`;
}
$("gamma").oninput = drawFocal; document.querySelectorAll("details").forEach(d => d.addEventListener("toggle", () => { if (d.contains($("focal"))) drawFocal(); }));

$("unfold").onclick = () => { unfold(!unfolded); if (unfolded && small()) scrollBy({ top: $("unfold").closest(".txt").getBoundingClientRect().top - VH * .57, behavior: calm ? "auto" : "smooth" });   // on a phone, the panel moves down to uncover the diagram
  tick("neuron", unfolded ? 7 : 2); };

/* ---------- chapter: the chip ---------- */
const BITS = [32, 16, 8, 6, 4, 3, 2], roundMemo = {}; let roundT;
function showBits(b, n) { const kb = D.params * b / 8 / 1024; $("bitsText").textContent = `${b} bits per weight`; $("bitsOut").innerHTML = `<div><b>${kb >= 1000 ? (kb / 1024).toFixed(1) + " MB" : Math.round(kb) + " KB"}</b><span>for all ${D.params.toLocaleString()} weights</span></div><div><b>${n} of ${TOTAL}</b><span>beats named correctly</span></div>`; }
function round() {
  const b = BITS[$("bits").value]; $("bitsText").textContent = `${b} bits per weight`; clearTimeout(roundT);
  roundT = setTimeout(() => {
    if (place !== "chip") return; if (leap) return round(); NET.quantize(b); const n = roundMemo[b] ??= strips.reduce((a, s) => a + s.beats.filter(x => run(x.spec, x.t).call === x.label).length, 0);
    showBits(b, n); out = result(beat); since = 0; wire();
  }, 60);
}
$("bits").oninput = round;

/* ---------- live panels ---------- */
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t), hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)), LIGHT = hex("#141922"), INKc = hex(INK), SHc = hex(SHAPE);
function heat(cv, get, dark) { const g = cv.getContext("2d", CPU), im = g.createImageData(12, 12); for (let f = 0; f < 12; f++) for (let t = 0; t < 12; t++) { const c = mix(LIGHT, dark, Math.min(1, get(f * 12 + t))), k = ((11 - f) * 12 + t) * 4; im.data.set([...c, 255], k); } g.putImageData(im, 0, 0); }
const bars = (el, P) => { if (!el.children.length) el.innerHTML = ["N", "S", "V"].map(c => `<div class="bar" style="--c:${CLS[c]}">${NAME[c]}<span><i></i></span><b></b></div>`).join(""); [...el.children].forEach((r, i) => { r.querySelector("i").style.width = P[i] * 100 + "%"; r.querySelector("b").textContent = Math.round(P[i] * 100) + "%"; }); };
let moving = strips[0].beats.find(b => b.label === "N" && b.at > 1500);
function move() {
  const r = run(moving.spec, rhythm(moving.rr, shift), cut), ms = Math.round(Math.abs(shift) * 1000); bars($("moved"), r.P);
  $("shiftText").textContent = (ms ? `${ms} ms ${shift < 0 ? "early" : "late"}. ` : "On time. ") + (r.call === "N" ? (ms ? "Still called normal." : "Only its timing will change, never its shape.") : `Now it is called ${SAY[r.call]}, with exactly the same shape.`); return r;
}
const inView = id => { const r = $(id).getBoundingClientRect(); return r.bottom > 0 && r.top < innerHeight; };
function live() {
  if (place === "wave") drawSlice(); else matter.u.pick.value = -1;
  if (place === "see" && inView("see")) { heat($("spec"), i => out.spec[i], INKc);[...$("maps").children].forEach((c, k) => { const m = k < 8 ? out.a : out.f, o = k % 8; let top = .4; for (let i = o; i < m.length; i += 8) top = Math.max(top, m[i]); heat(c, i => m[i * 8 + o] / top, SHc); }); }
  if (place === "decide") bars($("probs"), out.P);
  if (place === "hear") move();
  if (sel >= 0 && $("cA")) $("cA").style.width = Math.min(1, out.act[sel]) * 100 + "%";
}
const about = i => [["Shape neuron, along time", "A filter that watches how one frequency changes from moment to moment."], ["Shape neuron, along frequency", "A filter that watches which frequencies occur together at one moment."], ["Pattern neuron", "Combines the first sixteen feature maps into larger patterns."], ["Rhythm neuron", "Weighs five numbers based on R-R intervals. It never sees the shape."], ["Combining neuron", "Part of a dense layer. It takes in patterns and rhythm together."], [["Normal", "Early beat", "Ventricular beat"][i - 120] + " neuron", "One of three outputs. Softmax turns their scores into probabilities."]][LAYER(i)];
function meet(i) {
  sel = i; wire(); tick("neuron", i); const [n, t] = about(i), s = strengths(), k = links.reduce((a, [x, y], e) => a + ((x === i || y === i) && s[e] > .1), 0), el = $("who"), focus = document.activeElement?.id; el.hidden = false; document.body.classList.add("meeting");
  el.innerHTML = `<h2 style="color:${colorOf(i)}">${n}</h2><p>Number ${i + 1} of 123. ${t}</p>${LAYER(i) < 2 ? `<figure><canvas class="map" id="cW" style="height:34px"></canvas><figcaption>Its five learned weights. Blue excites it, red inhibits it.</figcaption></figure>` : ""}<div class="bar" style="grid-template-columns:62px 1fr;--c:${colorOf(i)}">Activity<span><i id="cA"></i></span></div><p>${k ? `${k} strong connection${k > 1 ? "s" : ""}, lit in the ${unfolded ? "diagram" : "brain"}.` : "Training removed nearly all its connections, so it does very little."}</p><div class="row"><button id="cP" aria-label="Previous neuron">Back</button><button id="cN">Next neuron</button><button id="cX">Done</button></div>`;
  if (LAYER(i) < 2) { const w = NET.layer[LAYER(i) ? "f" : "t"].w, c = $("cW"), q = [0, 1, 2, 3, 4].map(j => w[j * 8 + i % 8]), m = Math.max(...q.map(Math.abs)) || 1; c.width = 5; c.height = 1; const g = c.getContext("2d", CPU); q.forEach((x, j) => { g.fillStyle = `rgb(${mix(hex("#141922"), x > 0 ? SHc : hex(RHYTHM), Math.abs(x) / m).map(Math.round)})`; g.fillRect(j, 0, 1, 1); }); }
  $("cP").onclick = () => meet((i + 122) % 123); $("cN").onclick = () => meet((i + 1) % 123); $("cX").onclick = unmeet; if (focus && /^c[PN]$/.test(focus)) $(focus).focus(); live();
}
function unmeet() { if (sel < 0) return; const back = $("who").contains(document.activeElement); sel = -1; $("who").hidden = true; document.body.classList.remove("meeting"); if (back) $("meet").focus({ preventScroll: true }); wire(); }

/* ---------- sound, made on the spot ---------- */
// Every sound answers something the visitor did. Beats that pass on their own are silent.
const LOUD = LITE ? 1.5 : .7;                                       // phone speakers are quiet
let au = null, master, loud = false, stale = false, woke = 0, clicked = 0;
const pitch = i => 196 * 2 ** ([0, 2, 4, 7, 9][i % 5] / 12 + Math.floor(i / 5));   // a five-note scale, so any two notes agree
function wake(e) {                                                   // browsers allow sound only after a click, tap or key press, not after a scroll
  if (!loud || !e.isTrusted || e.key === "Escape" || (au?.state === "running" && !stale)) return; woke = performance.now();
  try { if (!au || stale) tune(); else au.resume().catch(() => { }); } catch { }
}
function tune() {
  au?.close().catch(() => { }); const me = au = new AudioContext(); master = au.createGain(); master.gain.value = LOUD; master.connect(au.destination); au.resume().then(() => { if (me === au) stale = false; }).catch(() => { });
}
document.addEventListener("visibilitychange", () => {                // an iPhone stops the sound of a tab left behind, and may still call it running. Its clock tells the truth
  if (!au) return; if (document.hidden) { stale = true; au.suspend().catch(() => { }); return; } if (!loud) return;
  const me = au, t = au.currentTime; au.resume().catch(() => { });
  setTimeout(() => { if (me !== au || document.hidden) return; if (au.state === "running" && au.currentTime > t) stale = false; else tune(); }, 400);
});
for (const e of ["pointerup", "click", "keydown"]) addEventListener(e, wake, { capture: true, passive: true });
$("sound").onclick = e => { loud = !loud; $("sound").setAttribute("aria-pressed", loud); if (navigator.audioSession) navigator.audioSession.type = loud ? "playback" : "auto"; wake(e);   // without this, an iPhone on silent mutes the page
  if (au) master.gain.setTargetAtTime(loud ? LOUD : 0, au.currentTime, .02); tick("neuron", 4); };
function note(f, len, vol, type = "sine", when = 0, to, soft = .008) { if (!loud || !au || (au.state !== "running" && performance.now() - woke > 400)) return; const t = au.currentTime + when, o = au.createOscillator(), g = au.createGain(); o.type = type; o.frequency.setValueAtTime(f, t); if (to) o.frequency.exponentialRampToValueAtTime(to, t + len); g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(vol, t + soft); g.gain.exponentialRampToValueAtTime(.0001, t + len); o.connect(g).connect(master); o.start(t); o.stop(t + len + .05); }
function tick(k, i = 0) {
  if (k === "lub") { note(78, .16, .24, "sine", 0, 42); note(104, .11, .14, "sine", .26, 58); if (LITE) { note(330, .12, .1, "sine", 0, 180); note(420, .09, .06, "sine", .26, 240); } }   // a phone speaker can't play the low notes
  if (k === "N") [329.6, 493.9].forEach((f, j) => note(f, .7, .07, "sine", .3 + j * .09)); if (k === "S") [440, 587.3, 440].forEach((f, j) => note(f, .4, .08, "triangle", .3 + j * .1)); if (k === "V") [196, 146.8].forEach((f, j) => note(f, .9, .11, "triangle", .3 + j * .13));
  if (k === "neuron") note(pitch(i % 10), .5, .1); if (k === "cut") note(420, .5, .1, "sawtooth", 0, 60); if (k === "prune") note(pitch(epoch % 10), .3, .06);
}
function dial() {                                                   // a quiet click every third of a screen, like turning a dial
  const t = performance.now(); if (leap && t > leap.until) leap = null; if (leap || trip) mark = S; if (Math.abs(S - mark) < VH / 3) return; mark = S;
  if (t - clicked > 180) { clicked = t; note(1500, .03, .04, "triangle", 0, 700, .002); }
}
function arrive(i) {                                                // each chapter has its own note, one step higher than the last. The end has its own chord, in resolve()
  const t = performance.now(), k = CH[i].k; if (k === "end" || (leap ? leap.k !== k : t - chimed < 250 || t - rung[k] < 1500)) return; chimed = rung[k] = t;
  const v = .11 * (196 / pitch(i)) ** .6; note(pitch(i), .9, v, "sine", 0, 0, .02); note(pitch(i) * 2, .5, v / 5, "sine", .02, 0, .02);   // higher notes sound louder, so they play softer
}

let resolved = false;
function resolve() {                                                // the closing chord plays each time the page reaches the bottom, at any speed. Half a screen back up readies it again
  const left = (document.documentElement.scrollHeight - innerHeight - S) / VH; if (left > .5) resolved = false; if (left > .3 || resolved || trip) return;
  resolved = true; [5, 7, 8, 10].forEach((n, j) => note(pitch(n), 1.8, .055, "sine", j * .11, 0, .02));
}
function climb(n) { if (n <= trip.step) return; trip.step = n; note(pitch(n), .9, .085 * (196 / pitch(n)) ** .5, "sine", 0, 0, .02); }   // a ride climbs the scale, one note per stretch of road and per neuron

/* ---------- the stream of beats ---------- */
const queue = []; let asked = null, blend = 0, lastV = 0;
document.querySelectorAll("#send [data-c]").forEach(b => b.onclick = () => { if (queue.length < 3) queue.push(b.dataset.c); $("sent").textContent = "On its way to the brain."; });
function seek(c) { const all = strips.flatMap(s => s.beats.filter(b => b.label === c && b.at > 260 && b.at < LEN - 400).map(b => [s, b])), [s, b] = rand(all); strip = s; pos = b.at - 120; asked = b; blend = 24; }
function emit() {                                                   // one ECG sample leaves the heart
  if (!asked && queue.length) seek(queue.shift());
  pos++; if (pos >= LEN - 60) { pos = 40; blend = 24; asked = null; }
  let v = strip.x[pos]; if (blend > 0) { v = lastV + (v - lastV) * (1 - blend / 25); blend--; } lastV = v; buf[count % BUF] = v; count++;
  for (const b of strip.beats) {
    const d = b.at - pos; if (d === (b.label === "V" ? 16 : 56)) { beatKind = b.label; beatT = 0; }
    if (d === 0) { flying.push({ b, at: count, mine: b === asked, s: strip }); if (b === asked) tick("lub"); }
    if (d === -70 && b === asked) asked = null;
  }
}
function fire(f) {
  if (trip && (trip.phase > 0 || !f.mine)) return;                   // on a ride, only the ridden beat counts
  beat = f.b; source = f.s; out = result(beat); since = 0; wire(); matter.beat(out.spec); live(); const c = out.call, ok = c === beat.label; if (f.mine && !trip) tick(c);
  if (f.mine && !trip) $("sent").innerHTML = `The network says <b style="color:${CLS[c]}">${SAY[c]}</b>. ${ok ? "The experts agree." : `The experts say ${SAY[beat.label]}. It got this one wrong.`}`;
}

/* ---------- ride a beat ---------- */
let trip = null;
function startRide() {
  if (trip) return; enter("home"); queue.length = 0; seek(rand(["S", "V", "N", "V"])); trip = { f: null, phase: 0, t: 0, step: 0 }; document.body.classList.add("riding"); $("skip").hidden = $("says").hidden = false; $("skip").focus({ preventScroll: true }); say("A beat leaves the heart");
}
let said = ""; const say = t => { if (t !== said) { said = t; $("says").textContent = t; } };
function endRide() { if (!trip) return; trip = asked = null; flying.forEach(f => f.mine = false); said = ""; document.body.classList.remove("riding"); $("skip").hidden = $("says").hidden = true; view.fly = 0; document.querySelector(".ride").focus({ preventScroll: true }); }
document.querySelector(".ride").onclick = startRide; $("skip").onclick = endRide;
const quad = (e, t) => { const [a, b] = links[e], s = XYZ[a], z = XYZ[b], m = s.clone().add(z).multiplyScalar(.5).lerp(v3(0, 14, 16), .3); return new THREE.QuadraticBezierCurve3(s, m, z).getPoint(t); };
function plan() {                                                   // the strongest route this beat really takes
  const s = strengths(), best = (from, l, w) => { let b = -1, m = -1; links.forEach(([a, z, L], e) => { if (L === l && (from < 0 || a === from)) { const v = s[e] * (w ? w(a, z) : 1); if (v > m) { m = v; b = e; } } }); return b; };
  const e0 = best(-1, 0, (a, z) => out.act[a] * out.act[z]), e1 = best(links[e0][1], 1, (a, z) => out.act[z]), e2 = links.findIndex(([a, z]) => a === links[e1][1] && z === 120 + "NSV".indexOf(out.call)); return [e0, e1, e2];
}
const RATE = () => trip ? (trip.phase === 1 ? .2 : .5) : 1;

/* ---------- camera ---------- */
class Finish extends Pass {                                         // a lens: highlights roll off instead of clipping, corners fall away, and fine grain hides banding
  constructor() {
    super(); this.quad = new FullScreenQuad(new THREE.ShaderMaterial({ depthTest: false, depthWrite: false, uniforms: { a: { value: null }, b: { value: bloom.renderTargetsHorizontal[0].texture }, g: { value: 1 }, T: { value: 0 } }, vertexShader: "varying vec2 u;void main(){u=uv;gl_Position=vec4(position.xy,0.,1.);}",
      fragmentShader: `uniform sampler2D a,b;uniform float T,g;varying vec2 u;void main(){vec2 d=u-.5;float v=dot(d*vec2(1.,.62),d*vec2(1.,.62));vec4 B=texture2D(b,u);vec3 c=pow(max(texture2D(a,u).rgb+B.rgb*B.a*g,0.),vec3(2.2))*1.12*(1.-1.1*v*(1.+v));
        float m=max(c.r,max(c.g,c.b)),t=m<.45?m:.45+.55*(1.-exp(-(m-.45)/.55));c*=t/max(m,1e-5);c=mix(c,vec3(t),.5*smoothstep(1.1,5.,m));c=pow(c,vec3(1./2.2));c=mix(c,c*c*(3.-2.*c),.18);
        c+=(fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233))+T)*43758.5453)-.5)*.016;gl_FragColor=vec4(c,1.);}` }));
  }
  setSize() { }
  render(gl, to, from) { const u = this.quad.material.uniforms; u.a.value = from.texture; u.g.value = bloom.enabled ? 1 : 0; u.T.value = calm ? 0 : clock % 7; gl.setRenderTarget(this.renderToScreen ? null : to); this.quad.render(gl); }
}
const view = { yaw: 0, pitch: 0, fly: 1, p: null, t: v3(), side: 0, up: 0 }; let W = 1, H = 1, down = null;
const comp = LITE ? null : new EffectComposer(gl, new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: 4 })), bloom = LITE ? null : new UnrealBloomPass(new THREE.Vector2(4, 4), .3, .6, .55); if (comp) { comp.addPass(new RenderPass(scene, cam)); comp.addPass(bloom); bloom.separate = true; comp.addPass(new Finish()); comp.passes[2].needsSwap = false; comp.renderTarget2.samples = 2; }   // Finish adds the glow, so the 4x buffer is resolved once a frame
const sharp = ratio, lighter = comp ? [() => samples(2), () => ratio = Math.min(ratio, 1), () => bloom.enabled = false, () => { samples(0); ratio *= .75; }] : [() => ratio = Math.max(1, ratio * .8), () => ratio = 1];   // what a slow machine gives up, in order
function samples(n) { for (const [t, most] of [[comp.renderTarget1, 4], [comp.renderTarget2, 2]]) { t.dispose(); t.samples = Math.min(n, most); } }
const soft = () => Math.min(ratio, Math.max(1, ratio * .7));           // sharpness while the page moves, when nobody can see the difference. The scene goes to renderTarget1 at rest and renderTarget2 in motion
function shade() {                                                   // darkens the scene behind the text. A CSS gradient froze the page for 0.2 s when it first faded in. Full size, because a stretched one shows stripes
  if (small()) return; const c = $("scrim"), w = Math.round(c.clientWidth * devicePixelRatio), h = Math.round(c.clientHeight * devicePixelRatio); if (c.width === w && c.height === h) return; c.width = w; c.height = h;
  const g = c.getContext("2d", CPU), f = g.createLinearGradient(0, 0, w, 0), [from, to, mid] = W > 1000 ? [.45, .66, "b8"] : [.32, .56, "c8"];
  f.addColorStop(from, "#03030600"); f.addColorStop(to, "#030306" + mid); f.addColorStop(1, "#030306d9"); g.fillStyle = f; g.fillRect(0, 0, w, h);
}
function size() { W = sc.clientWidth; H = sc.clientHeight; shade(); gl.setPixelRatio(ratio); gl.setSize(W, H, false); if (comp) { comp.setPixelRatio(ratio); comp.setSize(W, H); comp.renderTarget2.setSize(W * soft(), H * soft()); for (const t of [comp.renderTarget1, comp.renderTarget2]) gl.properties.get(t).__ignoreDepthValues = true; } cam.aspect = W / H; ribbon.material.uniforms.asp.value = W / H; layout(); measure(); drawLog(); drawNoise(); drawFocal(); if (place === "wave") drawSlice(); }
const A = v3(), UP = v3(0, 1, 0), A2 = v3(), T2 = v3();
function shot(c, eye, to) {                                          // where the camera stands in one chapter
  const k = c.k, p = clamp((S - c.top) / Math.max(1, c.h - VH * .6), 0, 1), sway = calm || down ? 0 : Math.sin(clock / 4.5) * .05;
  if (k === "trip") { const u = .02 + p * .4; road.getPointAt(Math.max(0, u - .07), eye); eye.add(v3(-6, 16, 52)); road.getPointAt(u + .1, to); return; }
  const d = DEST[k], wide = d.d > 600, z = wide && !layoutTall ? Math.max(1, 1.62 / cam.aspect) : layoutTall && !wide ? Math.max(1, .82 / cam.aspect) * 1.25 : Math.max(1, (layoutTall ? .5 : d.fit || 1) / cam.aspect);
  const y = d.yaw + view.yaw + sway + (p - .5) * (d.turn || (k === "wave" ? .9 : k === "chip" ? .7 : wide ? .1 : .4)), q = clamp(d.pitch + view.pitch, -1.35, 1.35), r = d.d * z / (k === "end" ? finale.s : 1);
  eye.set(Math.sin(y) * Math.cos(q), Math.sin(q), Math.cos(y) * Math.cos(q)).multiplyScalar(r).add(d.t); to.copy(d.t);
  if (k === "learn" && mo) {                                         // stand back until the whole diagram fits beside the text, or above it on a phone
    const T = layoutTall, y = -.17 + view.yaw + sway, q = clamp(.08 + view.pitch, -1.35, 1.35), sm = small(), free = W - (sm ? 0 : Math.min(430, W * .38) + Math.max(W * .05, 76)), top = VH * .57;   // free: the width the text leaves. top: where the panel below starts, measured on the part of the page Safari's bars leave
    const px = T ? Math.min((top - 118) / 283, W / 277) : sm ? Math.min((free - 130) / 286, (top - 76) / 190) : Math.min(H / .63 / 430, (free - 130) / 286), r = H / .63 / px;   // pixels per unit. The diagram is 286 units wide, plus 100 pixels for its answers
    const c = home.clone().add(T ? v3(0, 10 - (H * .29 - 77 - px * 127) / px, 0) : sm ? v3(50 / px - 18, 4 - (H * .29 - top / 2) / px, 0) : v3(((W * .31) - (free - 286 * px - 100) / 2) / px - 160, 0, 0));
    eye.lerp(v3(Math.sin(y) * Math.cos(q), Math.sin(q), Math.cos(y) * Math.cos(q)).multiplyScalar(r).add(c), mo); to.lerp(c, mo);
  }
}
function steer(dt) {
  if (trip && rideCam(dt)) return;
  let i = CH.length - 1; while (i && CH[i].f <= 0) i--; shot(CH[i], A, T2); let side = SIDE.has(CH[i].k) ? 1 : 0;
  if (i && CH[i].f < 1) { const f = CH[i].f, e2 = v3(), t2 = v3(); shot(CH[i - 1], e2, t2); A.lerpVectors(e2, A, f); T2.lerpVectors(t2, T2, 1 - (1 - f) ** (DEST[CH[i].k]?.lead || 1)); side = side * f + (SIDE.has(CH[i - 1].k) ? 1 - f : 0); }
  view.fly = Math.min(1, view.fly + dt / 1.7); const k = 1 - Math.exp(-dt * (view.fly < 1 ? 1.2 + 5 * ease(view.fly) : 9));
  if (!view.p) { view.p = A.clone(); view.t.copy(T2); }
  view.p.lerp(A, k); view.t.lerp(T2, k); cam.up.copy(UP); cam.position.copy(view.p); cam.lookAt(view.t);
  const first = CH[0].w * (1 - clamp(S / (VH * .5), 0, 1)), title = first + (W8.end || 0), sm = small(); view.side += ((sm ? 0 : side * .19) - view.side) * k; view.up += ((sm ? side * .21 + title * .1 : first * .17 + (W8.end || 0) * finale.up) - view.up) * k;
  cam.setViewOffset(W, H, W * view.side, H * view.up, W, H); cam.fov += (35 - cam.fov) * k; cam.updateProjectionMatrix();
}
const look = v3(), eye = v3();
function rideCam(dt) {
  const r = trip; r.t += dt; if (!r.f) r.f = flying.find(f => f.mine) || null;
  if (r.phase === 0) {
    const u = r.f ? clamp((count - r.f.at) / BUF, 0, 1) : 0, back = clamp(u - .1, 0, 1); road.getPointAt(back, eye); eye.add(v3(0, 13 - 7 * u, 16 * (1 - u))); if (!r.f) eye.add(v3(-26, 10, 46)); road.getPointAt(Math.min(1, u + .07), look);
    climb(Math.min(6, Math.floor(u * 7))); if (u > .3) say("This is its real ECG, crossing to the brain"); if (u > .74) say("Shape goes to the visual cortex. Timing goes to the auditory cortex.");
    if (r.f && beat === r.f.b && since < 1 && u >= .99 || (r.f && !flying.includes(r.f))) { r.phase = 1; r.route = plan(); }
  }
  if (r.phase === 1) {
    const legs = [[.02, .3], [.3, .6], [.62, .9]], i = since < .3 ? 0 : since < .61 ? 1 : 2, [a, b] = legs[i], t = clamp((since - a) / (b - a), 0, 1);
    world(quad(r.route[i], Math.max(0, t - .22))).add(v3(1.5, 3.5, 5)); eye.copy(world(quad(r.route[i], Math.max(0, t - .22)))).add(v3(2, 4, 7)); look.copy(world(quad(r.route[i], Math.min(1, t + .16))));
    climb(7 + i); say(i === 0 ? "A shape neuron fires" : i === 1 ? "Shape and rhythm combine" : "Three output neurons decide");
    if (since > .93) { r.phase = 2; r.t = 0; tick(out.call); }
  }
  if (r.phase === 2) { const v = world(XYZ[120 + "NSV".indexOf(out.call)]); look.copy(v); eye.copy(v).add(v3(46, 26, 150)); say(`It says ${SAY[out.call]}. ${out.call === beat.label ? "The expert agrees." : `The expert says ${SAY[beat.label]}.`}`); if (r.t > 4) { endRide(); return false; } }
  const k = 1 - Math.exp(-dt * (r.phase === 1 ? 5.5 : r.phase === 2 ? 2.4 : 3.4)); view.p.lerp(eye, k); view.t.lerp(look, k * 1.2 > 1 ? 1 : k * 1.2); cam.position.copy(view.p); cam.lookAt(view.t); cam.fov += ((r.phase === 1 ? 62 : 48) - cam.fov) * k; view.side *= 1 - k; view.up *= 1 - k; cam.setViewOffset(W, H, W * view.side, H * view.up, W, H); cam.updateProjectionMatrix(); return true;
}

/* ---------- pointer: drag sideways to look around, tap a neuron to meet it ---------- */
const V3 = v3(), screen = p => { V3.copy(p).project(cam); return [(V3.x + 1) * W / 2, (1 - V3.y) * H / 2, V3.z]; }, NEAR = new Set(["see", "hear", "decide", "learn"]);
function hit(x, y) { let best = -1, bd = small() ? 26 : 16; if (!NEAR.has(place)) return -1; XYZ.forEach((p, i) => { const [a, b, z] = screen(world(spot(i))), d = Math.hypot(a - x, b - y); if (z < 1 && d < bd) { bd = d; best = i; } }); return best; }
sc.onpointerdown = e => { down = { x: e.clientX, y: e.clientY, X: e.clientX, Y: e.clientY, m: 0 }; };
addEventListener("pointermove", e => {
  if (!down) { if (e.target === sc && !trip && e.pointerType === "mouse") sc.classList.toggle("hit", hit(e.clientX, e.clientY) >= 0); return; }
  view.yaw -= (e.clientX - down.x) * .006; if (e.pointerType === "mouse") view.pitch = clamp(view.pitch + (e.clientY - down.y) * .005, -1, 1); down.x = e.clientX; down.y = e.clientY; down.m = Math.max(down.m, Math.hypot(e.clientX - down.X, e.clientY - down.Y)); moved = performance.now();
});
addEventListener("pointerup", e => { const d = down; down = null; if (d && d.m < 7 && !trip) { const i = hit(e.clientX, e.clientY); if (i >= 0) meet(i); } }); addEventListener("pointercancel", () => { down = null; });
addEventListener("keydown", e => { if (e.key === "Escape") trip ? endRide() : unmeet(); });

$("tagW").textContent = D.log[WIN]?.text ?? "";

/* ---------- loop ---------- */
const fr = new THREE.Frustum(), ball = new THREE.Sphere(), seen = (c, r) => fr.setFromProjectionMatrix(M.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse)).intersectsSphere(ball.set(c, r));   // skip what is out of view
let last = performance.now(), owed = 0, slowFor = 0, pace = 1 / 60, tried = 0; const Q = new THREE.Quaternion(), M4 = new THREE.Matrix4(), S3 = v3(), born = last;
function frame(now) {
  requestAnimationFrame(frame);
  const real = (now - last) / 1000, dt = Math.min(.05, real); last = now; clock += dt; const rate = RATE();
  if (!document.hidden && now - born > 5000 && real < .5) {
    pace += (real - pace) * Math.min(1, real); slowFor = pace > (LITE ? .024 : .0205) ? slowFor + real : 0;
    if (slowFor > 2 && lighter.length && !window.KEEP) {
      if (LITE && tried && pace > tried * .9) { ratio = sharp; lighter.length = 0; }   // fewer pixels didn't help, as when Low Power Mode holds a phone at 30 frames, so it gets them back
      else { tried = pace; lighter.shift()(); } slowFor = 0; pace = 1 / 60; size();
    }
  }
  if (!replayTimer && !unfolded) owed += dt * FS * rate; while (owed >= 1) { emit(); owed--; } beatT += dt * rate; since += dt * rate; follow();
  unfolding(dt); for (const f of [...flying]) if (!unfolded && count - f.at >= BUF) { flying.splice(flying.indexOf(f), 1); fire(f); }
  const e = 1 - Math.exp(-dt * 3.2), w = k => trip ? 0 : W8[k] || 0, chipW = w("chip"), gone = Math.max(chipW, mo), body = trip || ["home", "heart", "trip", "clean", "wave", "end", "papers"].some(k => W8[k] > .01);
  if (!down && Math.abs(view.yaw) + Math.abs(view.pitch) > 0 && now - moved < 300) { const k = Math.exp(-dt * 1.5); view.yaw *= k; view.pitch *= k; }
  // heart
  const v = beatKind === "V", fl = flesh.uniforms; fl.t.value = beatT; fl.from.value = ORIGIN[beatKind]; fl.c.value = raw(CLS[beatKind]); fl.fast.value = v ? .75 : 1; fl.atr.value = v ? 0 : bump(beatT, .02, .2); fl.vent.value = v ? bump(beatT, .02, .5) * 1.15 : bump(beatT, .16, .5);
  // ribbon
  const g = ribbon.geometry.attributes, up = small() ? 13 : 15; let px = 0, py = 0, pz = 0;
  for (let i = RP - 1; i >= 0; i--) {
    const u = i / (RP - 1), k = count - 1 - Math.floor(u * (BUF - 1)), val = k >= 0 ? buf[k % BUF] : 0, p = roadP[i], y = p.y + val * up * (1 - .6 * ease(clamp((u - .82) / .18, 0, 1))), hot = Math.min(1, Math.abs(val) * .8); if (i === RP - 1) { px = p.x - .5; py = y; pz = p.z; }
    for (let s = 0; s < 2; s++) { const j = i * 2 + s; g.position.setXYZ(j, p.x, y, p.z); g.other.setXYZ(j, px, py, pz); g.k.setXYZ(j, s ? 1 : -1, u, hot); } px = p.x; py = y; pz = p.z;
  }
  g.position.needsUpdate = g.other.needsUpdate = g.k.needsUpdate = true;
  beads.forEach(([a, b], i) => { const f = flying[i], u = f ? (count - f.at) / BUF : -1; a.visible = u > .01 && gone < .5; b.visible = u > .6 && !cut.rhythm && place !== "wave" && place !== "see" && place !== "clean" && gone < .5; if (a.visible) { road.getPointAt(Math.min(1, u), a.position); a.position.y += up * .5; a.scale.setScalar(trip ? 5 : place === "trip" || place === "clean" ? 7 : f.mine ? 30 : 17); a.material.opacity = cut.shape ? .15 : .6; } if (b.visible) { wireR.path.getPointAt((u - .6) / .4, b.position); b.scale.setScalar(trip ? 6 : 15); } });
  wireR.visible = !cut.rhythm && gone < .9; const quiet = 1 - gone - w("wave") - w("see") - w("clean"); wireR.material.opacity = .75 * Math.max(0, quiet); ribbon.material.uniforms.on.value = 1 - gone; ribbon.visible = gone < .98;
  heart.scale.setScalar(1.12 * (1 - gone)); blood.visible = body; dust.rotation.y = clock * .004;
  if (body) { drops.forEach((d, i) => { d.a += d.v * dt * (1 + 2.5 * fl.vent.value); Q.setFromAxisAngle(d.ax, dt * .4); d.q.premultiply(Q); A.set(hearth.x + Math.cos(d.a) * d.r, hearth.y + d.y + Math.sin(d.a * 2) * 12, Math.sin(d.a) * d.r); blood.setMatrixAt(i, M4.compose(A, d.q, S3.setScalar(d.s * (1 - W8.wave) * clamp((A.distanceTo(home) - 95) / 40, 0, 1) * clamp((A.distanceTo(cam.position) - 60) / 80, 0, 1) * clear(A)))); }); blood.instanceMatrix.needsUpdate = true; }
  morph(dt); const pool = room.material.uniforms; pool.T.value = calm ? 0 : clock; pool.a.value.set(hearth.x, 1 - gone, hearth.z); pool.b.value.set(home.x, 1, home.z); pool.s.value.set(stage.x, w("test"), stage.z);
  chip.visible = chipW > .02; chip.scale.setScalar(Math.max(.01, chipW)); copper.uniforms.on.value = chipW; copper.uniforms.s.value = calm ? .3 : clock * .3; brainAt.scale.setScalar(1 - .5 * chipW); brainAt.position.set(home.x, home.y + 12 * chipW + (chipW ? Math.sin(clock * 1.2) * 2 * chipW : 0), home.z);
  // brain
  const on = skin.uniforms.on.value, act = skin.uniforms.act.value, want = [place === "see" && !cut.shape, place === "hear" && !cut.rhythm, place === "decide" && sel < 0, place === "decide" && sel < 0];
  on.set(...want.map((w, i) => on.getComponent(i) + (+w - on.getComponent(i)) * e)); skin.uniforms.fade.value += ((trip?.phase === 1 ? .24 : sel >= 0 ? .7 : 1.1) * (1 - ease(clamp(mo * 2, 0, 1))) - skin.uniforms.fade.value) * e;
  act.set(cut.shape ? 0 : flare(0) * .8, cut.rhythm ? 0 : flare(48) * .8, flare(56) * .55, flare(120) * .6);
  const inside = trip?.phase === 1; fibre.uniforms.dim.value += ((inside ? .45 : chipW > .5 ? .55 : place === "home" || sel >= 0 ? 1 : .95 + (1.15 - .95) * mo) * (learning() ? Math.min(1, 700 / drawn) ** (2.6 - mo) : 1) - fibre.uniforms.dim.value) * (learning() && drawn > 1500 ? 1 : unfolded ? 1 - Math.exp(-dt * 12) : e); const moving = comp && now - moved < 400; if (comp) comp.readBuffer = moving ? comp.renderTarget2 : comp.renderTarget1; halo.material.uniforms.px.value = H * (moving ? soft() : ratio) * (inside ? .35 : LITE ? 1.9 : 1.6) * (1 - .6 * chipW); if (bloom) bloom.strength += ((inside ? .14 : .3) - bloom.strength) * e;
  fibre.uniforms.now.value = since; fibre.uniforms.px.value = .62 / H; drawCells(); steer(dt); scene.updateMatrixWorld(); cam.updateMatrixWorld(); heart.visible = gone < .98 && seen(hearth, 105); brainAt.visible = seen(home, 115);   // after the camera moves, or the first frame has no heart
  comp ? comp.render(dt) : gl.render(scene, cam);
  // labels
  label();
  const open = !trip && place === "home" && S > VH * (small() ? 1 : .55);
  for (const { k, b, p } of PINS) { const [x, y, z] = screen(p()), show = open && z < 1 && !(k === "learn" && !R); b.classList.toggle("off", !show); if (show) { const left = k === "see" && !layoutTall, w = b.offsetWidth; b.style.transform = `translate(${clamp(left ? x - w * .4 : x + 14, 18, W - w - 40)}px,${clamp(y - (left ? 62 : 34), 60, H - 170)}px)`; } }
  for (const [c, F] of Object.entries(forms)) for (const [id, p, shift = ""] of F.tags) { const s = $(id).style, near = trip ? 0 : 1 - Math.abs(flow - CH.findIndex(h => h.k === c)), o = Math.max(0, (near - F.named) / (1 - F.named)); s.opacity = o; if (o) { const [x, y] = screen(p.clone().add(F.o)); if (!small() && x + (shift ? 0 : $(id).offsetWidth) > CH.find(h => h.k === c).x - 8) s.opacity = 0; s.transform = `translate(${shift ? Math.max(x, $(id).offsetWidth + 10) : x}px,${y}px) ${shift}`; } }
}
$("line").children[0].setAttribute("aria-current", true); lesion("shape", true); lesion("rhythm", true); if (R) setEpoch(R.epochs);
// turning a phone or resizing the window keeps the reader in the same chapter
addEventListener("resize", () => { if (sc.clientWidth !== W) { const to = leap?.k, c = trip ? CH.findLast(c => c.top <= S) || CH[0] : CH.find(c => c.k === place), u = (S - c.top) / c.h; size(); if (to) go(to, true); else scrollTo({ top: c.top + u * c.h, behavior: "instant" }); } else if (Math.abs(sc.clientHeight - H) > 1) size(); else measure(); }); size(); matter.beat(out.spec); wire(); out = result(beat);
drawSlice(); move(); bars($("probs"), out.P); showBits(8, "…");   // filled from the start, so reaching a chapter never changes its height and a jump lands where it aimed
const redraw = () => { drawLog(); drawNoise(); drawFocal(); if (place === "wave") drawSlice(); }; let redrawing;
document.fonts?.ready.then(redraw);
addEventListener("contextrestored", () => { clearTimeout(redrawing); redrawing = setTimeout(redraw, 50); }, true);   // a graphics reset blanks the flat charts, and the browser does not repaint them
{ // a link such as /#test lands where the chapter can be read. Reloading starts at the top (`scrollRestoration` in index.html).
  const land = () => { measure(); go(location.hash.slice(1), true); };
  if (location.hash && performance.getEntriesByType("navigation")[0]?.type === "navigate") { land(); addEventListener("load", land, { once: true }); } addEventListener("hashchange", land);
}
setInterval(() => { if (!document.hidden && place !== "end") $("beats").textContent = Math.max(2, Math.round((performance.now() - born) / 60000 * 70)).toLocaleString(); }, 2000);
async function ready() {                                             // every shader compiles at once, off the main thread, so the page answers while it waits
  const quads = new THREE.Scene(), target = comp?.renderTarget1 ?? null, all = [];
  if (comp) for (const m of [bloom.materialHighPassFilter, ...bloom.separableBlurMaterials, bloom.compositeMaterial]) quads.add(new THREE.Mesh(new THREE.PlaneGeometry(), m));
  gl.setRenderTarget(target); all.push(gl.compileAsync(scene, cam)); if (comp) all.push(gl.compileAsync(quads, cam));
  gl.setRenderTarget(null); if (comp) all.push(gl.compileAsync(comp.passes.at(-1).quad._mesh, cam)); await Promise.all(all);
  const hid = [], cut = []; scene.traverse(o => { if (!o.visible) hid.push(o); if (o.frustumCulled) cut.push(o); }); hid.forEach(o => o.visible = true); cut.forEach(o => o.frustumCulled = false); comp ? comp.render(0) : gl.render(scene, cam); hid.forEach(o => o.visible = false); cut.forEach(o => o.frustumCulled = true);   // draw everything once, unseen, so nothing stalls the first time it scrolls into view
  requestAnimationFrame(t => { last = t; frame(t); });
}
ready();
