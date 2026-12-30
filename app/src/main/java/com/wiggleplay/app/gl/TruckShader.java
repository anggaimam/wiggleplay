package com.wiggleplay.app.gl;

/**
 * The shader of the textured trucks: per-pixel light plus a clear coat (a glossy layer that mirrors the sky, a sun
 * highlight and light strips that glide over the body as the truck moves). The texture's alpha is the material mask written
 * by {@code tools/mint_to_mesh.py}: 0..127 = not paintable, 128..255 = paintable; inside each half the value is the gloss.
 */
final class TruckShader {

    private TruckShader() { }

    static final String VERTEX =
            "uniform mat4 uMvp;\n"
            + "uniform mat4 uModel;\n"
            + "uniform vec3 uEye;\n"
            + "uniform float uFogNear;\n"
            + "uniform float uFogFar;\n"
            + "attribute vec3 aPos;\n"
            + "attribute vec3 aNormal;\n"
            + "attribute vec2 aUv;\n"
            + "varying vec2 vUv;\n"
            + "varying vec3 vNormal;\n"
            + "varying vec3 vView;\n"
            + "varying float vGlide;\n"
            + "varying float vFog;\n"
            + "void main() {\n"
            + "  vec4 world = uModel * vec4(aPos, 1.0);\n"
            + "  vUv = aUv;\n"
            + "  vNormal = (uModel * vec4(aNormal, 0.0)).xyz;\n"
            + "  vView = uEye - world.xyz;\n"
            + "  vGlide = mod(world.x * 0.55 + world.z * 0.9, 6.2831853);\n"
            + "  vFog = clamp((length(vView) - uFogNear) / (uFogFar - uFogNear), 0.0, 1.0);\n"
            + "  gl_Position = uMvp * vec4(aPos, 1.0);\n"
            + "}\n";

    static final String FRAGMENT =
            "precision mediump float;\n"
            + "uniform sampler2D uTex;\n"
            + "uniform vec3 uSunDir;\n"
            + "uniform vec3 uSunColor;\n"
            + "uniform vec3 uSkyAmb;\n"
            + "uniform vec3 uGroundAmb;\n"
            + "uniform vec3 uZenith;\n"
            + "uniform vec3 uFogColor;\n"
            + "uniform vec4 uPaint;\n"
            + "uniform float uRef;\n"
            + "varying vec2 vUv;\n"
            + "varying vec3 vNormal;\n"
            + "varying vec3 vView;\n"
            + "varying float vGlide;\n"
            + "varying float vFog;\n"
            + "void main() {\n"
            + "  vec4 t = texture2D(uTex, vUv);\n"
            + "  float paintable = step(0.5, t.a);\n"
            + "  float gloss = clamp((t.a - 0.502 * paintable) * 2.0, 0.0, 1.0);\n"
            + "  vec3 base = t.rgb;\n"
            + "  if (uPaint.a * paintable > 0.5) base = uPaint.rgb * clamp(max(t.r, max(t.g, t.b)) / uRef, 0.35, 1.15);\n"
            + "  vec3 n = normalize(vNormal);\n"
            + "  vec3 v = normalize(vView);\n"
            + "  float nv = max(dot(n, v), 0.0);\n"
            + "  vec3 light = mix(uGroundAmb, uSkyAmb, 0.5 + 0.5 * n.y) + uSunColor * max(dot(n, -uSunDir), 0.0)\n"
            + "             + vec3(0.12) * nv;\n"
            + "  vec3 col = base * light;\n"
            + "  vec3 r = reflect(-v, n);\n"
            + "  vec3 env = r.y > 0.0 ? mix(uFogColor, uZenith, clamp(r.y * 1.6, 0.0, 1.0)) : uGroundAmb * 0.5;\n"
            + "  float edge = 1.0 - nv;\n"
            + "  float fresnel = 0.07 + 0.75 * edge * edge * edge;\n"
            + "  col = mix(col, env, gloss * fresnel);\n"
            // glass: the dark, very glossy, unpainted parts mirror much more of the sky and get a blue tint
            + "  float glass = (1.0 - paintable) * step(0.65, gloss) * (1.0 - step(0.45, max(t.r, max(t.g, t.b))));\n"
            + "  col = mix(col, env * 0.85 + vec3(0.02, 0.05, 0.10), glass * (0.3 + 0.5 * fresnel));\n"
            + "  float s = max(dot(r, -uSunDir), 0.0);\n"
            + "  s *= s; s *= s; s *= s; s *= s; s *= s;\n"
            + "  float strip = smoothstep(0.86, 1.0, sin(r.x * 5.0 + r.z * 2.0 + vGlide)) * smoothstep(0.1, 0.5, r.y);\n"
            + "  col += gloss * gloss * (uSunColor * s * 0.9 + vec3(0.22) * strip);\n"
            + "  gl_FragColor = vec4(mix(col, uFogColor, vFog), 1.0);\n"
            + "}\n";
}
