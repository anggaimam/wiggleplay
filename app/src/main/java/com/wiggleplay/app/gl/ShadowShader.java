package com.wiggleplay.app.gl;

/**
 * The shader of soft shadows. It draws with multiply blending (the frame colour times the output), so a shadow darkens
 * whatever lies under it: road, markings or ground. The mesh's {@code u} texture coordinate is the strength at each vertex
 * (0 = no shadow, 1 = full), which gives the soft edge. Shadows are slightly blue, like shade under a low warm sun.
 */
final class ShadowShader {

    private ShadowShader() { }

    static final String VERTEX =
            "uniform mat4 uMvp;\n"
            + "uniform mat4 uModel;\n"
            + "uniform vec3 uEye;\n"
            + "uniform float uFogNear;\n"
            + "uniform float uFogFar;\n"
            + "attribute vec3 aPos;\n"
            + "attribute vec2 aUv;\n"
            + "varying float vStrength;\n"
            + "void main() {\n"
            + "  vec4 world = uModel * vec4(aPos, 1.0);\n"
            + "  float fog = clamp((length(world.xyz - uEye) - uFogNear) / (uFogFar - uFogNear), 0.0, 1.0);\n"
            + "  vStrength = aUv.x * (1.0 - fog);\n"
            + "  gl_Position = uMvp * vec4(aPos, 1.0);\n"
            + "}\n";

    static final String FRAGMENT =
            "precision mediump float;\n"
            + "varying float vStrength;\n"
            + "void main() {\n"
            + "  float k = vStrength * vStrength * (3.0 - 2.0 * vStrength);\n"
            + "  gl_FragColor = vec4(mix(vec3(1.0), vec3(0.42, 0.45, 0.60), k), 1.0);\n"
            + "}\n";
}
