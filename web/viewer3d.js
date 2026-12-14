/**
 * KineCF · 零外部依赖 WebGL 3D 雕塑感人体工作台引擎（支持 Unity Scene View 6-DoF 摄像机）
 *
 * 特点：
 * - 纯原生 WebGL + GLSL（零 CDN / 零第三方库，100% 离线可用），具备硬件 24-bit 深度缓冲；
 * - 程序化解剖雕塑体素模型：收腰扩胸躯干、圆润骨盆、自然锥度大小腿/上下臂、圆润鞋型双脚、
 *   光滑椭球头部与深色亮面护目镜（一眼分清正反面、左右侧与朝向）；
 * - 棚拍级双色半球光 + 柔和轮廓光（Fresnel Rim）+ 缎面高光；
 * - 地面片元着色器实时渲染柔和脚底接触阴影、反走样棋盘格地台、方向坐标轴与地平线渐变融合；
 * - 顶部轻量 2D HUD 叠层负责清晰字体标注与右上角 Blender/Unity 风格 3D 方向球。
 */

(() => {
  "use strict";

  // Unity Scene View 风格 6-DoF 多角度标准机位预设（pitch < 0 表示俯视，快捷键 1~8）
  const CAM_PRESETS = {
    iso_fl: { yaw: -2.38, pitch: -0.26, dist: 3.95, pivotY: 0.92, label: "左前 45°" },
    iso_fr: { yaw: 2.38, pitch: -0.26, dist: 3.95, pivotY: 0.92, label: "右前 45°" },
    front: { yaw: Math.PI, pitch: -0.14, dist: 3.75, pivotY: 0.92, label: "正面" },
    back: { yaw: 0.0, pitch: -0.18, dist: 3.85, pivotY: 0.95, label: "背面追尾" },
    left: { yaw: -Math.PI * 0.5, pitch: -0.10, dist: 3.95, pivotY: 0.92, label: "左侧面" },
    right: { yaw: Math.PI * 0.5, pitch: -0.10, dist: 3.95, pivotY: 0.92, label: "右侧面" },
    top: { yaw: Math.PI * 0.5, pitch: -1.38, dist: 5.00, pivotY: 0.35, label: "高空俯视" },
    low_knee: { yaw: -2.15, pitch: -0.05, dist: 2.35, pivotY: 0.52, label: "下肢特写" },
  };

  const CAM_SHORTCUT_KEYS = {
    Digit1: "iso_fl",
    Digit2: "iso_fr",
    Digit3: "front",
    Digit4: "back",
    Digit5: "left",
    Digit6: "right",
    Digit7: "top",
    Digit8: "low_knee",
  };

  function getCameraBasis(yaw, pitch) {
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);
    const fwd = [sy * cp, sp, cy * cp];
    const right = [-cy, 0, sy];
    const up = [
      right[1] * fwd[2] - right[2] * fwd[1],
      right[2] * fwd[0] - right[0] * fwd[2],
      right[0] * fwd[1] - right[1] * fwd[0],
    ];
    return { fwd, right, up };
  }

  function createCameraFromPreset(presetKey, pivotX = 0, pivotZ = 0) {
    const p = CAM_PRESETS[presetKey] || CAM_PRESETS.iso_fl;
    const { fwd } = getCameraBasis(p.yaw, p.pitch);
    const pivot = [pivotX, p.pivotY, pivotZ];
    return {
      pos: [
        pivot[0] - fwd[0] * p.dist,
        pivot[1] - fwd[1] * p.dist,
        pivot[2] - fwd[2] * p.dist,
      ],
      pivot,
      yaw: p.yaw,
      pitch: p.pitch,
      dist: p.dist,
      animGoal: null,
    };
  }

  function syncCameraPivotFromForward(cam) {
    const { fwd } = getCameraBasis(cam.yaw, cam.pitch);
    cam.pivot = [
      cam.pos[0] + fwd[0] * cam.dist,
      cam.pos[1] + fwd[1] * cam.dist,
      cam.pos[2] + fwd[2] * cam.dist,
    ];
  }

  function syncCameraPosFromOrbit(cam) {
    const { fwd } = getCameraBasis(cam.yaw, cam.pitch);
    cam.pos = [
      cam.pivot[0] - fwd[0] * cam.dist,
      cam.pivot[1] - fwd[1] * cam.dist,
      cam.pivot[2] - fwd[2] * cam.dist,
    ];
  }

  function describeCameraView(yaw, pitch) {
    if (pitch < -1.0) return "俯视";
    if (pitch > 0.85) return "仰视";
    let a = ((yaw + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
    const deg = (a * 180) / Math.PI;
    if (Math.abs(deg) > 155) return "正面";
    if (Math.abs(deg) < 25) return "背面";
    if (deg <= -115) return "左前 45°";
    if (deg <= -65) return "左侧面";
    if (deg < 0) return "左后 45°";
    if (deg >= 115) return "右前 45°";
    if (deg >= 65) return "右侧面";
    return "右后 45°";
  }

  // ---------- 轻量 3D 向量与矩阵数学 ----------
  function vSub(a, b) {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  }
  function vAdd(a, b) {
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  }
  function vScale(a, s) {
    return [a[0] * s, a[1] * s, a[2] * s];
  }
  function vLerp(a, b, t) {
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
  }
  function vDot(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }
  function vCross(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
  }
  function vLen(a) {
    return Math.hypot(a[0], a[1], a[2]);
  }
  function vNorm(a, fallback = [0, 1, 0]) {
    const l = vLen(a);
    return l > 1e-6 ? [a[0] / l, a[1] / l, a[2] / l] : fallback.slice();
  }

  function mat4Mul(a, b) {
    const out = new Float32Array(16);
    for (let col = 0; col < 4; col++) {
      const b0 = b[col * 4], b1 = b[col * 4 + 1], b2 = b[col * 4 + 2], b3 = b[col * 4 + 3];
      out[col * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
      out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
      out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
      out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    return out;
  }

  function buildViewMatrix(pos, basis) {
    const r = basis.right;
    const u = basis.up;
    const f = basis.fwd;
    return new Float32Array([
      r[0], u[0], -f[0], 0,
      r[1], u[1], -f[1], 0,
      r[2], u[2], -f[2], 0,
      -vDot(r, pos), -vDot(u, pos), vDot(f, pos), 1,
    ]);
  }

  function buildPerspectiveMatrix(fovDeg, aspect, near, far) {
    const f = 1.0 / Math.tan((fovDeg * Math.PI) / 360.0);
    const nf = 1.0 / (near - far);
    return new Float32Array([
      f / Math.max(aspect, 0.1), 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  }

  function buildBasisModelMatrix(origin, xAxis, yAxis, zAxis, sx = 1, sy = 1, sz = 1) {
    const model = new Float32Array([
      xAxis[0] * sx, xAxis[1] * sx, xAxis[2] * sx, 0,
      yAxis[0] * sy, yAxis[1] * sy, yAxis[2] * sy, 0,
      zAxis[0] * sz, zAxis[1] * sz, zAxis[2] * sz, 0,
      origin[0], origin[1], origin[2], 1,
    ]);
    // 正交基的逆转置法线矩阵（支持非均匀缩放）
    const isx = 1.0 / Math.max(Math.abs(sx), 1e-5);
    const isy = 1.0 / Math.max(Math.abs(sy), 1e-5);
    const isz = 1.0 / Math.max(Math.abs(sz), 1e-5);
    const normalMat = new Float32Array([
      xAxis[0] * isx, xAxis[1] * isx, xAxis[2] * isx,
      yAxis[0] * isy, yAxis[1] * isy, yAxis[2] * isy,
      zAxis[0] * isz, zAxis[1] * isz, zAxis[2] * isz,
    ]);
    return { model, normalMat };
  }

  function buildSegmentTransform(pA, pB, refFwd, widthScale = 1.0) {
    const diff = vSub(pB, pA);
    const len = vLen(diff);
    if (len < 1e-4) return null;
    const yAxis = vScale(diff, 1.0 / len);
    let xRaw = vCross(yAxis, refFwd);
    if (vLen(xRaw) < 1e-4) {
      xRaw = vCross(yAxis, [1, 0, 0]);
      if (vLen(xRaw) < 1e-4) xRaw = vCross(yAxis, [0, 0, 1]);
    }
    const xAxis = vNorm(xRaw, [1, 0, 0]);
    const zAxis = vNorm(vCross(xAxis, yAxis), [0, 0, 1]);
    return buildBasisModelMatrix(pA, xAxis, yAxis, zAxis, widthScale, len, widthScale);
  }

  function hexToRgb01(hex) {
    const clean = (hex || "#3b82f6").replace("#", "");
    if (clean.length !== 6) return [0.35, 0.52, 0.82];
    return [
      parseInt(clean.slice(0, 2), 16) / 255,
      parseInt(clean.slice(2, 4), 16) / 255,
      parseInt(clean.slice(4, 6), 16) / 255,
    ];
  }

  // ---------- 程序化雕塑网格生成器 ----------
  /**
   * 沿 Y ∈ [0, 1] 按解剖截面轮廓 profile = [[y, rx, rz], ...] 生成带平滑解析法线的 3D 实体网格。
   */
  function createLoftedGeometry(profile, radialSegs = 22) {
    const positions = [];
    const normals = [];
    const indices = [];
    const rings = profile.length;

    // 预计算每个环上的斜率 dr/dy，用于生成光滑曲面法线
    const drxDy = [];
    const drzDy = [];
    for (let i = 0; i < rings; i++) {
      const i0 = Math.max(0, i - 1);
      const i1 = Math.min(rings - 1, i + 1);
      const dy = Math.max(1e-5, profile[i1][0] - profile[i0][0]);
      drxDy.push((profile[i1][1] - profile[i0][1]) / dy);
      drzDy.push((profile[i1][2] - profile[i0][2]) / dy);
    }

    for (let i = 0; i < rings; i++) {
      const [y, rx, rz] = profile[i];
      const isBottomPole = i === 0 && rx < 1e-5 && rz < 1e-5;
      const isTopPole = i === rings - 1 && rx < 1e-5 && rz < 1e-5;

      for (let j = 0; j <= radialSegs; j++) {
        const theta = (j / radialSegs) * Math.PI * 2;
        const ct = Math.cos(theta);
        const st = Math.sin(theta);

        positions.push(rx * ct, y, rz * st);

        if (isBottomPole) {
          normals.push(0, -1, 0);
        } else if (isTopPole) {
          normals.push(0, 1, 0);
        } else {
          // 切向量 T_theta = (-rx*st, 0, rz*ct)，T_y = (drx*ct, 1, drz*st)
          // 右手外法线 N = normalize(T_y × T_theta)
          const nx = rz * ct;
          const ny = -(rx * drzDy[i] * st * st + rz * drxDy[i] * ct * ct);
          const nz = rx * st;
          const nl = Math.hypot(nx, ny, nz) || 1.0;
          normals.push(nx / nl, ny / nl, nz / nl);
        }
      }
    }

    const stride = radialSegs + 1;
    for (let i = 0; i < rings - 1; i++) {
      for (let j = 0; j < radialSegs; j++) {
        const a = i * stride + j;
        const b = a + 1;
        const c = (i + 1) * stride + j;
        const d = c + 1;
        indices.push(a, c, b);
        indices.push(b, c, d);
      }
    }

    return {
      positions: new Float32Array(positions),
      normals: new Float32Array(normals),
      indices: new Uint16Array(indices),
    };
  }

  function createSphereGeometry(latSegs = 14, lonSegs = 20) {
    const profile = [];
    for (let i = 0; i <= latSegs; i++) {
      const phi = (i / latSegs) * Math.PI;
      const y = -Math.cos(phi);
      const r = Math.sin(phi);
      profile.push([y, r, r]);
    }
    return createLoftedGeometry(profile, lonSegs);
  }

  function createVisorGeometry(arcRad = 1.55, segs = 18) {
    // 贴合头部正前方的流线型弧面护目镜（位于局部 +Z 前脸）
    const positions = [];
    const normals = [];
    const indices = [];
    const yRows = [0.46, 0.56, 0.66];
    const rScale = [0.97, 1.04, 0.97];
    const rxBase = 0.088;
    const rzBase = 0.102;

    for (let r = 0; r < yRows.length; r++) {
      const y = yRows[r];
      const rs = rScale[r];
      for (let j = 0; j <= segs; j++) {
        const u = j / segs - 0.5;
        const ang = u * arcRad;
        const sa = Math.sin(ang);
        const ca = Math.cos(ang);
        const x = rxBase * rs * sa;
        const z = rzBase * rs * ca;
        positions.push(x, y, z);
        const n = vNorm([sa, (r - 1) * 0.18, ca], [0, 0, 1]);
        normals.push(n[0], n[1], n[2]);
      }
    }
    const stride = segs + 1;
    for (let r = 0; r < yRows.length - 1; r++) {
      for (let j = 0; j < segs; j++) {
        const a = r * stride + j;
        const b = a + 1;
        const c = (r + 1) * stride + j;
        const d = c + 1;
        indices.push(a, b, c);
        indices.push(b, d, c);
      }
    }
    return {
      positions: new Float32Array(positions),
      normals: new Float32Array(normals),
      indices: new Uint16Array(indices),
    };
  }

  function createFloorQuadGeometry(halfSize = 16.0) {
    return {
      positions: new Float32Array([
        -halfSize, 0, -halfSize,
        halfSize, 0, -halfSize,
        halfSize, 0, halfSize,
        -halfSize, 0, halfSize,
      ]),
      indices: new Uint16Array([0, 2, 1, 0, 3, 2]),
    };
  }

  // ---------- GLSL 着色器源码 ----------
  const MANNEQUIN_VS = `
    attribute vec3 aPos;
    attribute vec3 aNormal;
    uniform mat4 uModel;
    uniform mat4 uViewProj;
    uniform mat3 uNormalMat;
    varying vec3 vWorldPos;
    varying vec3 vNormal;
    void main() {
      vec4 wp = uModel * vec4(aPos, 1.0);
      vWorldPos = wp.xyz;
      vNormal = normalize(uNormalMat * aNormal);
      gl_Position = uViewProj * wp;
    }
  `;

  const MANNEQUIN_FS = `
    precision mediump float;
    varying vec3 vWorldPos;
    varying vec3 vNormal;
    uniform vec3 uCamPos;
    uniform vec3 uColor;
    uniform float uAlpha;
    uniform float uShininess;
    uniform float uRimStrength;
    uniform float uGhostMode;
    void main() {
      vec3 N = normalize(vNormal);
      if (!gl_FrontFacing) N = -N;
      vec3 V = normalize(uCamPos - vWorldPos);

      // 棚拍三点柔和布光：主软箱光 + 逆向暖轮廓补光 + 半球环境光
      vec3 L1 = normalize(vec3(0.55, 0.85, 0.48));
      vec3 L2 = normalize(vec3(-0.65, 0.45, -0.58));

      float wrap1 = clamp((dot(N, L1) + 0.42) / 1.42, 0.0, 1.0);
      float diff2 = max(dot(N, L2), 0.0);
      float hemi = 0.5 + 0.5 * N.y;

      vec3 skyCol = vec3(0.95, 0.97, 1.00);
      vec3 gndCol = vec3(0.68, 0.72, 0.78);
      vec3 ambient = mix(gndCol, skyCol, hemi) * 0.48;

      vec3 H = normalize(L1 + V);
      float spec = pow(max(dot(N, H), 0.0), uShininess) * (uShininess > 60.0 ? 0.58 : 0.24);
      float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.8);

      vec3 lit = uColor * (ambient + wrap1 * 0.66 + diff2 * 0.22);
      lit += vec3(1.0, 0.99, 0.97) * spec;
      lit += mix(uColor, vec3(1.0), 0.72) * fresnel * uRimStrength;

      // 极柔和距离空气透视
      float dist = length(uCamPos - vWorldPos);
      float fog = clamp((dist - 10.0) / 18.0, 0.0, 0.45);
      vec3 finalCol = mix(lit, vec3(0.935, 0.953, 0.978), fog);

      float outAlpha = uGhostMode > 0.5 ? clamp(uAlpha + fresnel * 0.36, 0.12, 0.75) : uAlpha;
      gl_FragColor = vec4(finalCol, outAlpha);
    }
  `;

  const FLOOR_VS = `
    attribute vec3 aPos;
    uniform mat4 uViewProj;
    varying vec3 vWorldPos;
    void main() {
      vWorldPos = aPos;
      gl_Position = uViewProj * vec4(aPos, 1.0);
    }
  `;

  const FLOOR_FS = `
    precision mediump float;
    varying vec3 vWorldPos;
    uniform vec3 uCamPos;
    uniform vec4 uShadows[5]; // xyz = 位置, w = 半径 (w <= 0 表示忽略)
    uniform vec3 uObstacle;   // x, z, radius (radius <= 0 表示无障碍物)

    void main() {
      vec2 p = vWorldPos.xz;
      float r = length(p);

      // 棋盘格 0.5m 柔和材质地台
      vec2 cell = floor(p * 2.0);
      float checker = mod(cell.x + cell.y, 2.0);
      vec3 col = mix(vec3(0.968, 0.977, 0.990), vec3(0.922, 0.942, 0.968), checker);

      // 细腻 0.5m 次网格与 1.0m 主网格线
      vec2 g05 = abs(fract(p * 2.0 - 0.5) - 0.5);
      float line05 = 1.0 - smoothstep(0.0, 0.022, min(g05.x, g05.y));
      vec2 g10 = abs(fract(p - 0.5) - 0.5);
      float line10 = 1.0 - smoothstep(0.0, 0.014, min(g10.x, g10.y));
      col = mix(col, vec3(0.84, 0.88, 0.93), line05 * 0.45);
      col = mix(col, vec3(0.75, 0.81, 0.88), line10 * 0.65);

      // 地面方向主轴：+Z 蓝色前进轴，+X 红色左侧轴
      float zAxis = 1.0 - smoothstep(0.008, 0.020, abs(p.x));
      float xAxis = 1.0 - smoothstep(0.008, 0.020, abs(p.y));
      float zMask = smoothstep(-3.8, -3.2, p.y) * (1.0 - smoothstep(3.2, 3.8, p.y));
      float xMask = smoothstep(-3.8, -3.2, p.x) * (1.0 - smoothstep(3.2, 3.8, p.x));
      col = mix(col, p.y >= 0.0 ? vec3(0.18, 0.42, 0.88) : vec3(0.55, 0.68, 0.88), zAxis * zMask * 0.72);
      col = mix(col, p.x >= 0.0 ? vec3(0.84, 0.24, 0.24) : vec3(0.85, 0.58, 0.58), xAxis * xMask * 0.70);

      // 中心舞台边界圆环（半径 3.6m）
      float ring = 1.0 - smoothstep(0.015, 0.035, abs(r - 3.6));
      col = mix(col, vec3(0.68, 0.75, 0.84), ring * 0.55);

      // 障碍物地面警戒圈
      if (uObstacle.z > 0.01) {
        float od = length(p - uObstacle.xy);
        float fill = 1.0 - smoothstep(uObstacle.z, uObstacle.z + 0.08, od);
        float border = 1.0 - smoothstep(0.012, 0.028, abs(od - (uObstacle.z + 0.07)));
        col = mix(col, vec3(0.88, 0.28, 0.28), fill * 0.22 + border * 0.55);
      }

      // 解析软阴影（骨盆主投影 + 双脚贴地 AO 接触阴影）
      float shadowOcc = 0.0;
      for (int i = 0; i < 5; i++) {
        vec4 s = uShadows[i];
        if (s.w > 0.001) {
          float h = max(s.y, 0.0);
          float rad = s.w * (1.0 + h * 0.65);
          float d = length(p - s.xz) / max(rad, 0.05);
          float atten = exp(-h * (i == 0 ? 0.55 : 4.2));
          float strength = (i == 0 ? 0.24 : 0.34) * atten;
          shadowOcc += strength * exp(-d * d * 1.65);
        }
      }
      col *= (1.0 - clamp(shadowOcc, 0.0, 0.48));

      // 柔和摄影棚地平线渐隐
      vec3 horizon = vec3(0.935, 0.953, 0.978);
      float fade = smoothstep(3.8, 12.0, r);
      col = mix(col, horizon, fade);
      gl_FragColor = vec4(col, 1.0);
    }
  `;

  const LINE_VS = `
    attribute vec3 aPos;
    uniform mat4 uViewProj;
    void main() {
      gl_Position = uViewProj * vec4(aPos, 1.0);
    }
  `;

  const LINE_FS = `
    precision mediump float;
    uniform vec4 uColor;
    void main() {
      gl_FragColor = uColor;
    }
  `;

  function compileShader(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const msg = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error(`WebGL shader error: ${msg}`);
    }
    return sh;
  }

  function createProgram(gl, vsSrc, fsSrc) {
    const prog = gl.createProgram();
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(`WebGL link error: ${gl.getProgramInfoLog(prog)}`);
    }
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return prog;
  }

  function uploadMesh(gl, geo) {
    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, geo.positions, gl.STATIC_DRAW);

    let normBuf = null;
    if (geo.normals) {
      normBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
      gl.bufferData(gl.ARRAY_BUFFER, geo.normals, gl.STATIC_DRAW);
    }

    const idxBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, geo.indices, gl.STATIC_DRAW);

    return { posBuf, normBuf, idxBuf, count: geo.indices.length };
  }

  // 解剖部位雕塑截面轮廓（单位：米，Y 轴 0..1 沿骨骼长度自适应拉伸）
  const MESH_PROFILES = {
    torso: [
      [0.00, 0.00, 0.00],
      [0.05, 0.105, 0.082],
      [0.24, 0.118, 0.092],
      [0.54, 0.150, 0.108],
      [0.80, 0.168, 0.112],
      [0.93, 0.136, 0.090],
      [0.98, 0.064, 0.058],
      [1.00, 0.00, 0.00],
    ],
    pelvis: [
      [0.00, 0.00, 0.00],
      [0.14, 0.112, 0.088],
      [0.48, 0.142, 0.106],
      [0.84, 0.128, 0.096],
      [0.96, 0.094, 0.078],
      [1.00, 0.00, 0.00],
    ],
    neck: [
      [0.00, 0.00, 0.00],
      [0.08, 0.048, 0.048],
      [0.50, 0.043, 0.044],
      [0.92, 0.044, 0.045],
      [1.00, 0.00, 0.00],
    ],
    head: [
      [0.00, 0.00, 0.00],
      [0.08, 0.050, 0.060],
      [0.24, 0.072, 0.084],
      [0.52, 0.087, 0.098],
      [0.78, 0.084, 0.095],
      [0.93, 0.056, 0.064],
      [1.00, 0.00, 0.00],
    ],
    thigh: [
      [0.00, 0.00, 0.00],
      [0.06, 0.066, 0.070],
      [0.28, 0.068, 0.072],
      [0.68, 0.054, 0.056],
      [0.94, 0.044, 0.046],
      [1.00, 0.00, 0.00],
    ],
    shin: [
      [0.00, 0.00, 0.00],
      [0.06, 0.044, 0.045],
      [0.30, 0.047, 0.052],
      [0.68, 0.035, 0.038],
      [0.94, 0.029, 0.031],
      [1.00, 0.00, 0.00],
    ],
    upperArm: [
      [0.00, 0.00, 0.00],
      [0.08, 0.045, 0.045],
      [0.32, 0.044, 0.046],
      [0.76, 0.037, 0.037],
      [0.94, 0.032, 0.032],
      [1.00, 0.00, 0.00],
    ],
    forearm: [
      [0.00, 0.00, 0.00],
      [0.08, 0.035, 0.035],
      [0.28, 0.037, 0.037],
      [0.75, 0.027, 0.025],
      [0.95, 0.022, 0.020],
      [1.00, 0.00, 0.00],
    ],
    foot: [
      [0.00, 0.00, 0.00],
      [0.08, 0.038, 0.034],
      [0.45, 0.043, 0.032],
      [0.84, 0.040, 0.024],
      [0.96, 0.026, 0.015],
      [1.00, 0.00, 0.00],
    ],
    cylinder: [
      [0.00, 0.00, 0.00],
      [0.001, 1.00, 1.00],
      [0.999, 1.00, 1.00],
      [1.00, 0.00, 0.00],
    ],
  };

  /**
   * 硬件加速 WebGL 3D 雕塑人体视口 + 轻量 2D 矢量 HUD 叠层
   */
  class SkeletonViewport {
    constructor(canvas, cameraRef, onCameraChange) {
      this.canvas = canvas;
      this.camera = cameraRef;
      this.onCameraChange = onCameraChange;
      this.dragMode = null;
      this.lastX = 0;
      this.lastY = 0;

      // 在 .canvas-box 内挂载透明 2D HUD 叠层，用于绘制清晰文字与 3D 方向球
      this.hudCanvas = document.createElement("canvas");
      this.hudCanvas.className = "viewport-hud";
      this.hudCanvas.style.cssText = "position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:2;";
      if (canvas.parentElement) {
        canvas.parentElement.appendChild(this.hudCanvas);
      }
      this.hudCtx = this.hudCanvas.getContext("2d");

      this.gl = canvas.getContext("webgl", {
        antialias: true,
        alpha: false,
        depth: true,
        preserveDrawingBuffer: false,
      });
      this.glError = "";
      if (this.gl) {
        try {
          this._initWebGL();
        } catch (err) {
          this.glError = String(err && err.message ? err.message : err);
          this.gl = null;
        }
      }
      canvas.addEventListener("webglcontextlost", (e) => {
        e.preventDefault();
        this.glLost = true;
      });
      canvas.addEventListener("webglcontextrestored", () => {
        this.glLost = false;
        try {
          this._initWebGL();
          if (this.onCameraChange) this.onCameraChange(false, "restore");
        } catch (err) {
          this.glError = String(err && err.message ? err.message : err);
        }
      });
      this._bindPointer();
    }

    _initWebGL() {
      const gl = this.gl;
      this.mannequinProg = createProgram(gl, MANNEQUIN_VS, MANNEQUIN_FS);
      this.floorProg = createProgram(gl, FLOOR_VS, FLOOR_FS);
      this.lineProg = createProgram(gl, LINE_VS, LINE_FS);

      this.mLoc = {
        aPos: gl.getAttribLocation(this.mannequinProg, "aPos"),
        aNormal: gl.getAttribLocation(this.mannequinProg, "aNormal"),
        uModel: gl.getUniformLocation(this.mannequinProg, "uModel"),
        uViewProj: gl.getUniformLocation(this.mannequinProg, "uViewProj"),
        uNormalMat: gl.getUniformLocation(this.mannequinProg, "uNormalMat"),
        uCamPos: gl.getUniformLocation(this.mannequinProg, "uCamPos"),
        uColor: gl.getUniformLocation(this.mannequinProg, "uColor"),
        uAlpha: gl.getUniformLocation(this.mannequinProg, "uAlpha"),
        uShininess: gl.getUniformLocation(this.mannequinProg, "uShininess"),
        uRimStrength: gl.getUniformLocation(this.mannequinProg, "uRimStrength"),
        uGhostMode: gl.getUniformLocation(this.mannequinProg, "uGhostMode"),
      };

      this.fLoc = {
        aPos: gl.getAttribLocation(this.floorProg, "aPos"),
        uViewProj: gl.getUniformLocation(this.floorProg, "uViewProj"),
        uCamPos: gl.getUniformLocation(this.floorProg, "uCamPos"),
        uShadows: gl.getUniformLocation(this.floorProg, "uShadows[0]"),
        uObstacle: gl.getUniformLocation(this.floorProg, "uObstacle"),
      };

      this.lLoc = {
        aPos: gl.getAttribLocation(this.lineProg, "aPos"),
        uViewProj: gl.getUniformLocation(this.lineProg, "uViewProj"),
        uColor: gl.getUniformLocation(this.lineProg, "uColor"),
      };

      this.meshes = {
        sphere: uploadMesh(gl, createSphereGeometry(14, 20)),
        visor: uploadMesh(gl, createVisorGeometry(1.55, 18)),
        floor: uploadMesh(gl, createFloorQuadGeometry(16.0)),
      };
      for (const [k, prof] of Object.entries(MESH_PROFILES)) {
        this.meshes[k] = uploadMesh(gl, createLoftedGeometry(prof, k === "cylinder" ? 32 : 22));
      }
      this.trailBuf = gl.createBuffer();
    }

    _bindPointer() {
      const c = this.canvas;
      c.addEventListener("contextmenu", (e) => e.preventDefault());
      c.addEventListener("pointerdown", (e) => {
        if (e.button === 2) {
          this.dragMode = "look";
        } else if (e.button === 1 || (e.button === 0 && e.shiftKey)) {
          this.dragMode = "pan";
        } else {
          this.dragMode = "orbit";
        }
        this.camera.animGoal = null;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        c.setPointerCapture(e.pointerId);
      });
      c.addEventListener("pointermove", (e) => {
        if (!this.dragMode) return;
        const dx = e.clientX - this.lastX;
        const dy = e.clientY - this.lastY;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        this.camera.animGoal = null;

        if (this.dragMode === "look") {
          this.camera.yaw -= dx * 0.0055;
          this.camera.pitch = Math.max(-1.46, Math.min(1.46, this.camera.pitch - dy * 0.0055));
          syncCameraPivotFromForward(this.camera);
        } else if (this.dragMode === "orbit") {
          this.camera.yaw -= dx * 0.0085;
          this.camera.pitch = Math.max(-1.46, Math.min(1.46, this.camera.pitch - dy * 0.0075));
          syncCameraPosFromOrbit(this.camera);
        } else if (this.dragMode === "pan") {
          const { right, up } = getCameraBasis(this.camera.yaw, this.camera.pitch);
          const panSpeed = Math.max(0.002, this.camera.dist * 0.0019);
          for (let k = 0; k < 3; k++) {
            const delta = (-dx * right[k] + dy * up[k]) * panSpeed;
            this.camera.pos[k] += delta;
            this.camera.pivot[k] += delta;
          }
          if (this.camera.pos[1] < 0.08) this.camera.pos[1] = 0.08;
        }
        if (this.onCameraChange) this.onCameraChange(true, this.dragMode);
      });
      c.addEventListener("pointerup", () => {
        this.dragMode = null;
      });
      c.addEventListener("pointercancel", () => {
        this.dragMode = null;
      });
      c.addEventListener("wheel", (e) => {
        e.preventDefault();
        this.camera.animGoal = null;
        const { fwd } = getCameraBasis(this.camera.yaw, this.camera.pitch);
        const step = -e.deltaY * Math.max(0.0018, this.camera.dist * 0.00085);
        const nextDist = Math.max(0.55, Math.min(14.0, this.camera.dist - step));
        const actualStep = this.camera.dist - nextDist;
        this.camera.dist = nextDist;
        this.camera.pos[0] += fwd[0] * actualStep;
        this.camera.pos[1] = Math.max(0.08, this.camera.pos[1] + fwd[1] * actualStep);
        this.camera.pos[2] += fwd[2] * actualStep;
        syncCameraPivotFromForward(this.camera);
        if (this.onCameraChange) this.onCameraChange(false, "zoom");
      }, { passive: false });
      c.addEventListener("dblclick", () => {
        if (this.onCameraChange) this.onCameraChange(false, "focus");
      });
    }

    _ensureSize() {
      const rect = this.canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = Math.max(10, Math.round(rect.width * dpr));
      const ch = Math.max(10, Math.round(rect.height * dpr));
      if (this.canvas.width !== cw || this.canvas.height !== ch) {
        this.canvas.width = cw;
        this.canvas.height = ch;
      }
      if (this.hudCanvas.width !== cw || this.hudCanvas.height !== ch) {
        this.hudCanvas.width = cw;
        this.hudCanvas.height = ch;
      }
      return { w: rect.width, h: rect.height, cw, ch, dpr };
    }

    projectWorld(pt, vp, w, h) {
      const x = pt[0], y = pt[1], z = pt[2];
      const cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12];
      const cy = vp[1] * x + vp[5] * y + vp[9] * z + vp[13];
      const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
      if (cw <= 0.15) return null;
      return {
        x: ((cx / cw) * 0.5 + 0.5) * w,
        y: (0.5 - (cy / cw) * 0.5) * h,
        w: cw,
      };
    }

    _estimateBodyForward(joints) {
      const ax = (joints[1][0] - joints[2][0]) + (joints[16][0] - joints[17][0]);
      const az = (joints[1][2] - joints[2][2]) + (joints[16][2] - joints[17][2]);
      const n = Math.hypot(-az, ax);
      if (n < 1e-5) return [0, 0, 1];
      return [-az / n, 0, ax / n];
    }

    _drawMesh(mesh, transform, colorRgb, alpha, shininess = 34.0, rimStrength = 0.42, ghostMode = 0.0) {
      const gl = this.gl;
      const loc = this.mLoc;

      gl.bindBuffer(gl.ARRAY_BUFFER, mesh.posBuf);
      gl.enableVertexAttribArray(loc.aPos);
      gl.vertexAttribPointer(loc.aPos, 3, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, mesh.normBuf);
      gl.enableVertexAttribArray(loc.aNormal);
      gl.vertexAttribPointer(loc.aNormal, 3, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.idxBuf);
      gl.uniformMatrix4fv(loc.uModel, false, transform.model);
      gl.uniformMatrix3fv(loc.uNormalMat, false, transform.normalMat);
      gl.uniform3fv(loc.uColor, colorRgb);
      gl.uniform1f(loc.uAlpha, alpha);
      gl.uniform1f(loc.uShininess, shininess);
      gl.uniform1f(loc.uRimStrength, rimStrength);
      gl.uniform1f(loc.uGhostMode, ghostMode);

      gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_SHORT, 0);
    }

    _drawMannequin(joints, palette, highlightSet, alpha, ghostMode) {
      if (!joints || joints.length < 22) return;
      const fwd = this._estimateBodyForward(joints);
      const isHi = (ids) => Boolean(highlightSet && ids.some((id) => highlightSet.has(id)));
      const pickCol = (ids, normalRgb) => (isHi(ids) ? palette.highlight : normalRgb);

      // 1. 骨盆雕塑体（下延 6cm 至 spine1，留出腰部关节槽）
      const spineUp = vNorm(vSub(joints[3], joints[0]), [0, 1, 0]);
      const pelvBase = vSub(joints[0], vScale(spineUp, 0.065));
      const pelvTop = vAdd(joints[3], vScale(spineUp, 0.01));
      const pelvTf = buildSegmentTransform(pelvBase, pelvTop, fwd, 1.0);
      if (pelvTf) this._drawMesh(this.meshes.pelvis, pelvTf, pickCol([0, 1, 2], palette.pelvis), alpha, 28, 0.38, ghostMode);

      // 2. 收腰扩胸上躯干雕塑体（略高于 spine1 起步，自然露出深色腰椎/胸椎关节衔接感）
      const torsoDir = vSub(joints[12], joints[3]);
      const torsoLen = vLen(torsoDir);
      if (torsoLen > 1e-4) {
        const yAxis = vScale(torsoDir, 1.0 / torsoLen);
        const shAcross = vSub(joints[16], joints[17]); // +X 指向左侧
        const xAxis = vNorm(vSub(shAcross, vScale(yAxis, vDot(shAcross, yAxis))), [1, 0, 0]);
        const zAxis = vNorm(vCross(xAxis, yAxis), fwd);
        const torsoOrigin = vAdd(joints[3], vScale(yAxis, 0.02));
        const torsoTf = buildBasisModelMatrix(torsoOrigin, xAxis, yAxis, zAxis, 1.0, Math.max(0.1, torsoLen - 0.01), 1.0);
        this._drawMesh(this.meshes.torso, torsoTf, pickCol([3, 6, 9], palette.torso), alpha, 32, 0.44, ghostMode);
      }

      // 3. 颈部与雕塑头部 + 深色亮面护目镜（明确朝向）
      const neckTf = buildSegmentTransform(joints[9], joints[15], fwd, 1.0);
      if (neckTf) this._drawMesh(this.meshes.neck, neckTf, pickCol([12], palette.joint), alpha, 64, 0.55, ghostMode);

      const headUp = vNorm(vSub(joints[15], joints[12]), [0, 1, 0]);
      // 若头部相对躯干发生侧偏（如向左转头干预），让护目镜朝向随之自然偏转
      const torsoLat = vNorm(vSub(joints[16], joints[17]), [1, 0, 0]);
      const headOffset = vSub(joints[15], joints[12]);
      const latShift = vDot(headOffset, torsoLat);
      const turnedFwd = vNorm(vAdd(fwd, vScale(torsoLat, latShift * 9.0)), fwd);
      const headRight = vNorm(vCross(headUp, turnedFwd), [1, 0, 0]);
      const headFwd = vNorm(vCross(headRight, headUp), turnedFwd);
      // 头部底座位于头心下方 11cm，使 21cm 高的雕塑头自然衔接于颈顶
      const headBase = vSub(joints[15], vScale(headUp, 0.11));
      const headTf = buildBasisModelMatrix(headBase, headRight, headUp, headFwd, 1.0, 0.21, 1.0);
      this._drawMesh(this.meshes.head, headTf, pickCol([15], palette.head), alpha, 42, 0.48, ghostMode);
      if (!ghostMode) {
        this._drawMesh(this.meshes.visor, headTf, palette.visor, alpha, 110, 0.55, 0.0);
      }

      // 4. 四肢解剖锥度壳段（两端微缩 6% 留出精致机械关节凹槽，让每个屈伸枢纽一目了然）
      const limbSegments = [
        { a: 1, b: 4, mesh: this.meshes.thigh, ids: [1, 4], col: palette.limb, trimA: 0.08, trimB: 0.08 },
        { a: 2, b: 5, mesh: this.meshes.thigh, ids: [2, 5], col: palette.limbRight, trimA: 0.08, trimB: 0.08 },
        { a: 4, b: 7, mesh: this.meshes.shin, ids: [4, 7], col: palette.limb, trimA: 0.08, trimB: 0.07 },
        { a: 5, b: 8, mesh: this.meshes.shin, ids: [5, 8], col: palette.limbRight, trimA: 0.08, trimB: 0.07 },
        { a: 16, b: 18, mesh: this.meshes.upperArm, ids: [16, 18], col: palette.limb, trimA: 0.10, trimB: 0.09 },
        { a: 17, b: 19, mesh: this.meshes.upperArm, ids: [17, 19], col: palette.limbRight, trimA: 0.10, trimB: 0.09 },
        { a: 18, b: 20, mesh: this.meshes.forearm, ids: [18, 20], col: palette.limb, trimA: 0.09, trimB: 0.08 },
        { a: 19, b: 21, mesh: this.meshes.forearm, ids: [19, 21], col: palette.limbRight, trimA: 0.09, trimB: 0.08 },
      ];
      for (const seg of limbSegments) {
        const pStart = vLerp(joints[seg.a], joints[seg.b], seg.trimA);
        const pEnd = vLerp(joints[seg.a], joints[seg.b], 1.0 - seg.trimB);
        const tf = buildSegmentTransform(pStart, pEnd, fwd, 1.0);
        if (tf) {
          this._drawMesh(seg.mesh, tf, pickCol(seg.ids, seg.col), alpha, 34, 0.42, ghostMode);
        }
      }

      // 5. 雕塑运动鞋双脚（从脚踝后跟延伸至脚尖）
      for (const [ank, toe, ids] of [[7, 10, [7, 10]], [8, 11, [8, 11]]]) {
        const dir = vSub(joints[toe], joints[ank]);
        const l = vLen(dir);
        const heel = l > 1e-4 ? vSub(joints[ank], vScale(dir, 0.28)) : joints[ank];
        const tip = l > 1e-4 ? vAdd(joints[toe], vScale(dir, 0.16)) : joints[toe];
        const tf = buildSegmentTransform(heel, tip, [0, 1, 0], 1.0);
        if (tf) this._drawMesh(this.meshes.foot, tf, pickCol(ids, palette.shoe), alpha, 48, 0.40, ghostMode);
      }

      // 6. 高辨识度精密机械关节球（深钛灰高光材质，受干预关节高亮珊瑚橙 + 外发光环）
      const jointSpheres = [
        { idx: 3, r: 0.072, col: palette.joint, ring: false },  // 腰部核心枢纽
        { idx: 12, r: 0.044, col: palette.joint, ring: false }, // 颈部枢纽
        { idx: 16, r: 0.056, col: palette.joint, ring: true },  // 左肩
        { idx: 17, r: 0.056, col: palette.joint, ring: true },  // 右肩
        { idx: 1, r: 0.062, col: palette.joint, ring: true },   // 左髋
        { idx: 2, r: 0.062, col: palette.joint, ring: true },   // 右髋
        { idx: 4, r: 0.052, col: palette.joint, ring: true },   // 左膝
        { idx: 5, r: 0.052, col: palette.joint, ring: true },   // 右膝
        { idx: 18, r: 0.041, col: palette.joint, ring: true },  // 左肘
        { idx: 19, r: 0.041, col: palette.joint, ring: true },  // 右肘
        { idx: 7, r: 0.039, col: palette.joint, ring: true },   // 左踝
        { idx: 8, r: 0.039, col: palette.joint, ring: true },   // 右踝
        { idx: 20, r: 0.035, col: palette.shoe, ring: true },   // 左腕/手
        { idx: 21, r: 0.035, col: palette.shoe, ring: true },   // 右腕/手
      ];
      const I = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
      const haloQueue = [];
      for (const js of jointSpheres) {
        const hi = isHi([js.idx]);
        const r = hi ? js.r * 1.15 : js.r;
        const tf = buildBasisModelMatrix(joints[js.idx], I[0], I[1], I[2], r, r, r);
        this._drawMesh(
          this.meshes.sphere,
          tf,
          hi ? palette.highlightJoint : js.col,
          alpha,
          hi ? 90 : 78,
          hi ? 0.72 : 0.65,
          ghostMode
        );
        if (hi && !ghostMode && js.ring) {
          haloQueue.push({ pos: joints[js.idx], r: r * 1.42 });
        }
      }

      // 受干预关节点的半透明全息外环（精准定位单变量受限/编辑枢纽）
      if (haloQueue.length) {
        const gl = this.gl;
        gl.depthMask(false);
        for (const hq of haloQueue) {
          const htf = buildBasisModelMatrix(hq.pos, I[0], I[1], I[2], hq.r, hq.r, hq.r);
          this._drawMesh(this.meshes.sphere, htf, palette.highlightJoint, 0.22, 96, 0.95, 1.0);
        }
        gl.depthMask(true);
      }
    }

    _drawTrailWebGL(pts, colorRgba, vp) {
      if (!pts || pts.length < 2) return;
      const gl = this.gl;
      const verts = new Float32Array(pts.length * 3);
      for (let i = 0; i < pts.length; i++) {
        verts[i * 3 + 0] = pts[i][0];
        verts[i * 3 + 1] = 0.014;
        verts[i * 3 + 2] = pts[i][2];
      }
      gl.useProgram(this.lineProg);
      gl.uniformMatrix4fv(this.lLoc.uViewProj, false, vp);
      gl.uniform4fv(this.lLoc.uColor, colorRgba);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.trailBuf);
      gl.bufferData(gl.ARRAY_BUFFER, verts, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(this.lLoc.aPos);
      gl.vertexAttribPointer(this.lLoc.aPos, 3, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.LINE_STRIP, 0, pts.length);
    }

    render(options) {
      const { w, h, cw, ch, dpr } = this._ensureSize();
      const basis = getCameraBasis(this.camera.yaw, this.camera.pitch);
      const view = buildViewMatrix(this.camera.pos, basis);
      const proj = buildPerspectiveMatrix(45, w / Math.max(h, 1), 0.08, 60.0);
      const vp = mat4Mul(proj, view);

      if (this.gl && !this.glLost) {
        this._renderWebGL(options, cw, ch, vp);
      }
      this._renderHud(options, w, h, dpr, basis, vp);
    }

    _renderWebGL(options, cw, ch, vp) {
      const gl = this.gl;
      gl.viewport(0, 0, cw, ch);
      gl.clearColor(0.935, 0.953, 0.978, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

      // 1. 渲染带解析软阴影与棋盘格的 3D 动捕棚地台
      gl.useProgram(this.floorProg);
      gl.uniformMatrix4fv(this.fLoc.uViewProj, false, vp);
      gl.uniform3fv(this.fLoc.uCamPos, this.camera.pos);

      const shadowData = new Float32Array(20); // 5 x vec4
      const mainJ = options.skeleton?.joints;
      if (mainJ && mainJ.length >= 12) {
        const casters = [
          [mainJ[0][0], mainJ[0][1], mainJ[0][2], 0.34],
          [mainJ[10][0], mainJ[10][1], mainJ[10][2], 0.14],
          [mainJ[11][0], mainJ[11][1], mainJ[11][2], 0.14],
          [mainJ[7][0], mainJ[7][1], mainJ[7][2], 0.11],
          [mainJ[8][0], mainJ[8][1], mainJ[8][2], 0.11],
        ];
        for (let i = 0; i < 5; i++) {
          shadowData.set(casters[i], i * 4);
        }
      }
      gl.uniform4fv(this.fLoc.uShadows, shadowData);
      const obs = options.obstacle;
      gl.uniform3f(this.fLoc.uObstacle, obs ? obs.x : 0, obs ? obs.z : 0, obs ? obs.radius : 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.meshes.floor.posBuf);
      gl.enableVertexAttribArray(this.fLoc.aPos);
      gl.vertexAttribPointer(this.fLoc.aPos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.meshes.floor.idxBuf);
      gl.drawElements(gl.TRIANGLES, this.meshes.floor.count, gl.UNSIGNED_SHORT, 0);

      // 2. 地面轨迹
      if (options.showTrail) {
        if (options.primaryTrail) {
          const c1 = hexToRgb01(options.primaryColor || "#1d4ed8");
          this._drawTrailWebGL(options.primaryTrail, [c1[0], c1[1], c1[2], 0.85], vp);
        }
        if (options.secondaryTrail) {
          const c2 = hexToRgb01(options.secondaryColor || "#ea580c");
          this._drawTrailWebGL(options.secondaryTrail, [c2[0], c2[1], c2[2], 0.92], vp);
        }
      }

      // 3. 准备雕塑人体着色器
      gl.useProgram(this.mannequinProg);
      gl.uniformMatrix4fv(this.mLoc.uViewProj, false, vp);
      gl.uniform3fv(this.mLoc.uCamPos, this.camera.pos);

      // 3a. 实心主人体雕塑模型
      if (options.skeleton) {
        const isFactual = !options.skeleton.highlightSet;
        const palette = isFactual
          ? {
              head: [0.87, 0.91, 0.96],
              torso: [0.24, 0.47, 0.86],
              pelvis: [0.19, 0.37, 0.72],
              limb: [0.42, 0.63, 0.94],
              limbRight: [0.35, 0.56, 0.88],
              joint: [0.14, 0.20, 0.30],
              shoe: [0.15, 0.22, 0.36],
              visor: [0.08, 0.13, 0.22],
              highlight: [0.92, 0.38, 0.09],
              highlightJoint: [1.00, 0.42, 0.06],
            }
          : {
              head: [0.90, 0.92, 0.95],
              torso: [0.42, 0.49, 0.60],
              pelvis: [0.34, 0.41, 0.52],
              limb: [0.62, 0.68, 0.76],
              limbRight: [0.55, 0.61, 0.70],
              joint: [0.15, 0.19, 0.26],
              shoe: [0.18, 0.23, 0.31],
              visor: [0.08, 0.12, 0.18],
              highlight: [0.92, 0.38, 0.10],
              highlightJoint: [1.00, 0.40, 0.05],
            };
        this._drawMannequin(options.skeleton.joints, palette, options.skeleton.highlightSet, 1.0, 0.0);
      }

      // 3b. 半透明同屏叠加事实基准（蓝瓷全息虚影，关闭深度写入防透明穿帮）
      if (options.ghostSkeleton) {
        gl.depthMask(false);
        const ghostPalette = {
          head: [0.30, 0.55, 0.96],
          torso: [0.22, 0.48, 0.94],
          pelvis: [0.22, 0.48, 0.94],
          limb: [0.30, 0.56, 0.96],
          limbRight: [0.30, 0.56, 0.96],
          joint: [0.18, 0.40, 0.85],
          shoe: [0.22, 0.46, 0.88],
          visor: [0.16, 0.34, 0.72],
          highlight: [0.30, 0.56, 0.96],
          highlightJoint: [0.30, 0.56, 0.96],
        };
        this._drawMannequin(options.ghostSkeleton.joints, ghostPalette, null, 0.26, 1.0);
        gl.depthMask(true);
      }

      // 3c. 半透明红色立体圆柱障碍物
      if (obs) {
        gl.depthMask(false);
        const I = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
        const tf = buildBasisModelMatrix([obs.x, 0.005, obs.z], I[0], I[1], I[2], obs.radius, 1.05, obs.radius);
        this._drawMesh(this.meshes.cylinder, tf, [0.86, 0.22, 0.22], 0.44, 64, 0.55, 0.0);
        gl.depthMask(true);
      }

      if (this.mLoc.aNormal >= 0) {
        gl.disableVertexAttribArray(this.mLoc.aNormal);
      }
    }

    _renderHud(options, w, h, dpr, basis, vp) {
      const ctx = this.hudCtx;
      if (!ctx) return;
      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      if (!this.gl || this.glLost) {
        ctx.fillStyle = "#f1f5f9";
        ctx.fillRect(0, 0, w, h);
        ctx.fillStyle = "#475569";
        ctx.font = "500 13px 'Segoe UI', system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(
          this.glLost ? "WebGL 上下文恢复中…" : `当前浏览器未启用 WebGL${this.glError ? ` (${this.glError})` : ""}`,
          w * 0.5,
          h * 0.5
        );
        ctx.restore();
        return;
      }

      // 1. 地面坐标方向文字标签
      const pZ = this.projectWorld([0, 0.02, 3.65], vp, w, h);
      const pX = this.projectWorld([3.65, 0.02, 0], vp, w, h);
      ctx.font = "600 11px 'Segoe UI', system-ui, sans-serif";
      if (pZ && pZ.x > 10 && pZ.x < w - 50 && pZ.y > 20 && pZ.y < h - 10) {
        ctx.fillStyle = "#1d4ed8";
        ctx.fillText("前方 +Z", pZ.x + 4, pZ.y + 4);
      }
      if (pX && pX.x > 10 && pX.x < w - 45 && pX.y > 20 && pX.y < h - 10) {
        ctx.fillStyle = "#dc2626";
        ctx.fillText("左 +X", pX.x + 4, pX.y + 4);
      }

      // 障碍物标签
      if (options.obstacle) {
        const obs = options.obstacle;
        const pObs = this.projectWorld([obs.x, 1.18, obs.z], vp, w, h);
        if (pObs) {
          ctx.font = "600 10.5px Consolas, monospace";
          ctx.fillStyle = "#991b1b";
          ctx.textAlign = "center";
          ctx.fillText(`障碍物 R=${Number(obs.radius).toFixed(2)}m`, pObs.x, pObs.y);
          ctx.textAlign = "left";
        }
      }

      // 2. 左上角机位方位 HUD
      const viewLabel = describeCameraView(this.camera.yaw, this.camera.pitch);
      const p = this.camera.pos;
      const flyTag = options.isFlying ? " · 飞行中" : "";
      const txt = `${viewLabel} · 机位 (${p[0].toFixed(1)}, ${p[1].toFixed(1)}, ${p[2].toFixed(1)})m${flyTag}`;
      ctx.font = "500 11px 'Segoe UI', Consolas, monospace";
      const tw = ctx.measureText(txt).width;
      ctx.fillStyle = options.isFlying ? "rgba(239, 246, 255, 0.92)" : "rgba(255, 255, 255, 0.84)";
      ctx.strokeStyle = options.isFlying ? "rgba(37, 99, 235, 0.55)" : "rgba(148, 163, 184, 0.45)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(10, 10, tw + 14, 22, 5);
      else ctx.rect(10, 10, tw + 14, 22);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = options.isFlying ? "#1d4ed8" : "#334155";
      ctx.fillText(txt, 17, 24.5);

      // 3. 右上角 Blender/Unity 风格 3D 方向球
      const ox = w - 42;
      const oy = 42;
      const len = 24;
      const handles = [
        { v: [1, 0, 0], label: "X", pos: true, color: "#dc2626" },
        { v: [-1, 0, 0], label: "", pos: false, color: "#dc2626" },
        { v: [0, 1, 0], label: "Y", pos: true, color: "#16a34a" },
        { v: [0, -1, 0], label: "", pos: false, color: "#16a34a" },
        { v: [0, 0, 1], label: "Z", pos: true, color: "#2563eb" },
        { v: [0, 0, -1], label: "", pos: false, color: "#2563eb" },
      ].map((item) => ({
        ...item,
        d: {
          x: vDot(item.v, basis.right),
          y: vDot(item.v, basis.up),
          z: vDot(item.v, basis.fwd),
        },
      }));
      handles.sort((a, b) => b.d.z - a.d.z);

      ctx.fillStyle = "rgba(255, 255, 255, 0.78)";
      ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(ox, oy, 31, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      for (const item of handles) {
        const ex = ox + item.d.x * len;
        const ey = oy - item.d.y * len;
        if (item.pos) {
          ctx.strokeStyle = item.color;
          ctx.lineWidth = 2;
          ctx.globalAlpha = 0.85;
          ctx.beginPath();
          ctx.moveTo(ox, oy);
          ctx.lineTo(ex, ey);
          ctx.stroke();

          ctx.fillStyle = item.color;
          ctx.globalAlpha = 1.0;
          ctx.beginPath();
          ctx.arc(ex, ey, 7, 0, Math.PI * 2);
          ctx.fill();

          ctx.fillStyle = "#ffffff";
          ctx.font = "700 9.5px Consolas, monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(item.label, ex, ey + 0.5);
        } else {
          ctx.fillStyle = "#ffffff";
          ctx.strokeStyle = item.color;
          ctx.lineWidth = 1.4;
          ctx.globalAlpha = 0.55;
          ctx.beginPath();
          ctx.arc(ex, ey, 4.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }
      ctx.restore();
    }
  }

  window.KineViewer3D = {
    CAM_PRESETS,
    CAM_SHORTCUT_KEYS,
    getCameraBasis,
    createCameraFromPreset,
    syncCameraPivotFromForward,
    syncCameraPosFromOrbit,
    describeCameraView,
    SkeletonViewport,
  };
})();
