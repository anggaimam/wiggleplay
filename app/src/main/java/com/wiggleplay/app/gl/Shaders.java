package com.wiggleplay.app.gl;

/**
 * The one shader program of the 3D view: palette texture (or a flat colour), a hemisphere light plus one coloured sun,
 * a procedural detail texture on the static world, and distance fog. Light and fog are computed per vertex; the
 * fragment shader reads the palette, one detail sample, and mixes.
 *
 * <p>Detail: the world position (scaled) is a varying; the vertex shader picks the quadrant of the detail atlas, the
 * strength and the scale from the palette block the vertex's uv lies in (one block per triangle, so they do not change inside
 * a triangle). {@code uDetailOn}: 0 = none, 1 = from the uv, 2 = force the ground sand (flat items without uvs).
 */
final class Shaders {

    private Shaders() { }

    /** Sun direction (the way the light travels), normalised in code before it is sent to the shader. */
    static final float SUN_X = -0.4f, SUN_Y = -0.8f, SUN_Z = -0.45f;

    /** Vertex shader. */
    static final String VERTEX =
            "uniform mat4 uMvp;\n"
            + "uniform mat4 uModel;\n"
            + "uniform mediump vec3 uSunDir;\n"
            + "uniform vec3 uSkyAmb;\n"
            + "uniform vec3 uGroundAmb;\n"
            + "uniform mediump vec3 uSunColor;\n"
            + "uniform float uUnlit;\n"
            + "uniform float uDetailOn;\n"
            + "uniform vec3 uEye;\n"
            + "uniform float uFogNear;\n"
            + "uniform float uFogFar;\n"
            + "attribute vec3 aPos;\n"
            + "attribute vec3 aNormal;\n"
            + "attribute vec2 aUv;\n"
            + "varying vec2 vUv;\n"
            + "varying vec3 vLight;\n"
            + "varying float vFog;\n"
            + "varying vec2 vDetUv;\n"
            + "varying vec3 vDet;\n"
            + "uniform float uMist;\n"
            + "varying highp vec3 vRoad;\n"
            + "varying mediump vec3 vView;\n"
            + "varying mediump vec2 vMist;\n"
            + "void main() {\n"
            + "  vec4 world = uModel * vec4(aPos, 1.0);\n"
            + "  vec3 n = normalize((uModel * vec4(aNormal, 0.0)).xyz);\n"
            + "  vec3 hemi = mix(uGroundAmb, uSkyAmb, 0.5 + 0.5 * n.y) + uSunColor * max(dot(n, -uSunDir), 0.0);\n"
            + "  vLight = uUnlit > 0.5 ? vec3(1.0) : hemi;\n"
            + "  float d = length(world.xyz - uEye);\n"
            + "  vFog = clamp((d - uFogNear) / (uFogFar - uFogNear), 0.0, 1.0);\n"
            + "  vUv = aUv;\n"
            // palette block index of the vertex: 16x16 blocks, 32 per row, the first row is not a block row
            + "  float blk = floor(aUv.x * 32.0) + 32.0 * (floor(aUv.y * 32.0) - 1.0);\n"
            + "  float q = 3.0;\n"
            + "  float strength = 0.4;\n"
            + "  float scale = 0.5;\n"
            + "  if (blk < 10.0 || ((blk > 99.5 && blk < 103.5) || (blk > 105.5 && blk < 106.5))) { q = 1.0; strength = 0.7; scale = 1.0; }\n"
            + "  else if (blk > 15.5 && blk < 18.5) { q = 0.0; strength = 1.2; scale = 0.25; }\n"
            + "  else if (blk > 20.5 && blk < 26.5) { q = 2.0; strength = 0.8; scale = 0.25; }\n"
            + "  if (uDetailOn > 1.5) { q = 0.0; strength = 1.2; scale = 0.25; }\n"
            + "  vDet = vec3(mod(q, 2.0) * 0.5, floor(q * 0.5) * 0.5, uDetailOn > 0.5 ? strength : 0.0);\n"
            // the height is added so walls get grain too, not streaks
            + "  vDetUv = (world.xz + world.yy) * scale;\n"
            // the road: asphalt, its paint and dashes, in the static world only
            + "  float road = 0.0;\n"
            + "  if (uDetailOn > 0.5 && uDetailOn < 1.5 && ((blk > 99.5 && blk < 101.5) || (blk > 105.5 && blk < 106.5))) road = 1.0;\n"
            + "  vRoad = vec3(world.xz * 0.125, road);\n"
            + "  vView = uEye - world.xyz;\n"
            // mist that lies close to the ground, warmer when looking towards the sun
            + "  float mist = uMist * (1.0 - clamp(world.y / 2.4, 0.0, 1.0)) * clamp((d - 9.0) / 40.0, 0.0, 1.0);\n"
            + "  float toSun = max(dot(-vView / max(d, 0.001), -uSunDir), 0.0);\n"
            + "  vMist = vec2(uDetailOn > 0.5 ? mist : 0.0, toSun * toSun * toSun);\n"
            + "  gl_Position = uMvp * vec4(aPos, 1.0);\n"
            + "}\n";

    /** Fragment shader (medium precision, with a high precision varying for the detail uv where the GPU has it). */
    static final String FRAGMENT =
            "precision mediump float;\n"
            + "#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
            + "varying highp vec2 vDetUv;\n"
            + "#else\n"
            + "varying mediump vec2 vDetUv;\n"
            + "#endif\n"
            + "uniform sampler2D uTex;\n"
            + "uniform sampler2D uDetail;\n"
            + "uniform float uFlat;\n"
            + "uniform vec3 uColor;\n"
            + "uniform vec3 uSrc;\n"
            + "uniform vec3 uFogColor;\n"
            + "uniform float uAlpha;\n"
            + "varying vec2 vUv;\n"
            + "varying vec3 vLight;\n"
            + "varying float vFog;\n"
            + "varying vec3 vDet;\n"
            + "#ifdef GL_FRAGMENT_PRECISION_HIGH\n"
            + "varying highp vec3 vRoad;\n"
            + "#else\n"
            + "varying mediump vec3 vRoad;\n"
            + "#endif\n"
            + "varying vec3 vView;\n"
            + "varying vec2 vMist;\n"
            + "uniform sampler2D uRoad;\n"
            + "uniform mediump vec3 uSunDir;\n"
            + "uniform mediump vec3 uSunColor;\n"
            + "uniform vec3 uZenith;\n"
            + "uniform float uWet;\n"
            + "uniform float uRich;\n"
            + "uniform sampler2D uRefl;\n"
            + "uniform vec2 uInvSize;\n"
            + "uniform vec2 uMotion;\n"
            + "void main() {\n"
            + "  vec3 tx = texture2D(uTex, vUv).rgb;\n"
            + "  vec3 base = uFlat > 0.5 ? uColor : tx;\n"
            + "  if (uFlat > 1.5) {\n"
            + "    float mx = max(tx.r, max(tx.g, tx.b)), d = mx - min(tx.r, min(tx.g, tx.b));\n"
            + "    float h = 0.0;\n"
            + "    if (d > 0.0001) h = mx == tx.r ? mod((tx.g - tx.b) / d, 6.0) : (mx == tx.g ? (tx.b - tx.r) / d + 2.0 : (tx.r - tx.g) / d + 4.0);\n"
            + "    float dh = abs(h / 6.0 - uSrc.x);\n"
            + "    dh = min(dh, 1.0 - dh);\n"
            + "    base = (d > 0.4 * mx && dh < uSrc.y) ? uColor * clamp(mx / uSrc.z, 0.35, 1.15) : tx;\n"
            + "  }\n"
            + "  vec3 light = vLight;\n"
            + "  float wet = 0.0, puddle = 0.0;\n"
            + "  vec3 n = vec3(0.0, 1.0, 0.0);\n"
            + "  vec2 bump = vec2(0.0);\n"
            + "  if (vRoad.z > 0.99) {\n"
            // three samples along the way the camera moves: the surface smears with speed (motion blur)
            + "    vec2 m = uMotion * 0.125;\n"
            + "    float soft = length(uMotion) * 1.4;\n"
            + "    vec4 s;\n"
            // the full picture takes two samples along the movement; the light one takes a single softened sample
            + "    if (uRich > 0.5) {\n"
            + "      s = (texture2D(uRoad, vRoad.xy + m * 0.25, soft * 1.2)\n"
            + "          + texture2D(uRoad, vRoad.xy + m * 0.75, soft * 1.2)) * 0.5;\n"
            + "    } else {\n"
            + "      s = texture2D(uRoad, vRoad.xy + m * 0.5, soft * 1.5);\n"
            + "    }\n"
            // roughness: dry asphalt 0.85, wet 0.2, puddles close to 0
            + "    float w = texture2D(uRoad, vRoad.xy * 0.21).b;\n"
            + "    wet = smoothstep(0.54, 0.62, w) * uWet;\n"
            + "    puddle = smoothstep(0.625, 0.655, w) * uWet;\n"
            + "    bump = (s.rg - 0.502) * 2.0 * (1.0 - puddle);\n"
            + "    n = normalize(vec3(bump.x, 1.0, bump.y));\n"
            + "    light += uSunColor * clamp(dot(n, -uSunDir) + uSunDir.y, -0.3, 0.6);\n"
            + "    base *= 1.0 + (s.a - 0.502) * 0.9 * (1.0 - puddle) * (1.0 - vFog);\n"
            + "    base *= 1.0 - 0.3 * wet - 0.2 * puddle;\n"
            + "  } else if (vDet.z > 0.001) {\n"
            // the grain softens as the camera speeds up (the second argument picks a smaller copy of the picture)
            + "    float soft = length(uMotion) * 1.8;\n"
            + "    float d = texture2D(uDetail, vDet.xy + fract(vDetUv) * 0.496 + 0.002, soft).r;\n"
            + "    base *= 1.0 + (d - 0.5) * vDet.z * (1.0 - vFog);\n"
            // a second, much larger layer: broad patches of lighter and darker colour
            + "    if (uRich > 0.5) {\n"
            + "      float b = texture2D(uDetail, vDet.xy + fract(vDetUv * 0.11) * 0.496 + 0.002, 1.0 + soft).r;\n"
            + "      base *= 1.0 + (b - 0.5) * 0.55 * vDet.z * (1.0 - vFog);\n"
            + "    }\n"
            + "  }\n"
            + "  vec3 col = base * light;\n"
            + "  if (wet > 0.001) {\n"
            + "    float rough = mix(mix(0.85, 0.2, wet), 0.02, puddle);\n"
            + "    vec3 v = normalize(vView);\n"
            + "    vec3 r = reflect(-v, n);\n"
            + "    float edge = 1.0 - max(dot(n, v), 0.0);\n"
            + "    float smoothness = clamp((0.85 - rough) / 0.83, 0.0, 1.0);\n"
            + "    vec3 env = mix(uFogColor, uZenith, clamp(r.y * 2.0, 0.0, 1.0));\n"
            + "    col = mix(col, env, smoothness * (0.12 + 0.3 * puddle + 0.6 * edge * edge * edge));\n"
            + "    float g = max(dot(r, -uSunDir), 0.0);\n"
            + "    col += uSunColor * smoothness * pow(g, 4.0 + 90.0 * smoothness) * 1.3;\n"
            // planar reflection: the trucks drawn mirrored into a small picture; the rougher the road, the more blurred
            + "    if (uInvSize.x > 0.0) {\n"
            + "      vec2 at = gl_FragCoord.xy * uInvSize + bump * 0.012;\n"
            + "      vec2 spread = vec2(0.0, 0.004 + rough * 0.07);\n"
            + "      vec4 t = texture2D(uRefl, at) * 0.5 + texture2D(uRefl, at + spread) * 0.25\n"
            + "          + texture2D(uRefl, at - spread) * 0.25;\n"
            + "      float k = smoothness * (0.35 + 0.55 * puddle);\n"
            + "      col = col * (1.0 - t.a * k) + t.rgb * k;\n"
            + "    }\n"
            + "  }\n"
            + "  col = mix(col, mix(uFogColor, uSunColor * 1.15, vMist.y), vMist.x);\n"
            + "  col = mix(col, uFogColor, vFog);\n"
            + "  gl_FragColor = vec4(col, uAlpha);\n"
            + "}\n";
}
