package com.wiggleplay.app.gl;

/**
 * The shader of the sunbeams: warm light added on top of the picture. The mesh's {@code u} is the strength at each vertex.
 * Beams fade out close to the camera, so they never fill the screen.
 */
final class GlowShader {

    private GlowShader() { }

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
            + "  float d = length(world.xyz - uEye);\n"
            + "  float fog = clamp((d - uFogNear) / (uFogFar - uFogNear), 0.0, 1.0);\n"
            + "  vStrength = aUv.x * (1.0 - fog) * clamp((d - 5.0) / 14.0, 0.0, 1.0);\n"
            + "  gl_Position = uMvp * vec4(aPos, 1.0);\n"
            + "}\n";

    static final String FRAGMENT =
            "precision mediump float;\n"
            + "uniform vec3 uSunColor;\n"
            + "varying float vStrength;\n"
            + "void main() {\n"
            + "  gl_FragColor = vec4(uSunColor * vStrength, 1.0);\n"
            + "}\n";
}
