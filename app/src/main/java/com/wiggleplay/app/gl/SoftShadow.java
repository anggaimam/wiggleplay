package com.wiggleplay.app.gl;

/** The soft shadow blob under and behind a truck: a flat ellipse with full strength inside and a soft rim. Plain Java. */
public final class SoftShadow {

    private static final int SEGMENTS = 20;

    private SoftShadow() { }

    /**
     * An ellipse on the ground around the origin.
     * @param halfX half size along x
     * @param halfZ half size along z
     * @param strength strength in the middle, 0..1
     * @return the mesh (one part; {@code u} is the strength)
     */
    public static MeshData ellipse(float halfX, float halfZ, float strength) {
        float[] v = new float[(1 + 2 * SEGMENTS) * 8];
        short[] ix = new short[SEGMENTS * 9];
        put(v, 0, 0f, 0f, strength);
        int k = 0;
        for (int i = 0; i < SEGMENTS; i++) {
            double a = 2.0 * Math.PI * i / SEGMENTS;
            float s = (float) Math.sin(a), c = (float) Math.cos(a);
            put(v, 1 + i, s * halfX * 0.6f, c * halfZ * 0.6f, strength * 0.85f);
            put(v, 1 + SEGMENTS + i, s * halfX, c * halfZ, 0f);
        }
        for (int i = 0; i < SEGMENTS; i++) {
            int i2 = (i + 1) % SEGMENTS;
            int in = 1 + i, in2 = 1 + i2, out = 1 + SEGMENTS + i, out2 = 1 + SEGMENTS + i2;
            ix[k++] = 0; ix[k++] = (short) in; ix[k++] = (short) in2;
            ix[k++] = (short) in; ix[k++] = (short) out; ix[k++] = (short) out2;
            ix[k++] = (short) in; ix[k++] = (short) out2; ix[k++] = (short) in2;
        }
        return new MeshData(true, new MeshData.Part[] {new MeshData.Part("soft", -1, new float[] {0f, 0f, 0f},
                new float[] {0f, 0f, 0f, 1f}, new float[] {1f, 1f, 1f}, v, ix, 1 + 2 * SEGMENTS)});
    }

    private static void put(float[] v, int i, float x, float z, float strength) {
        v[i * 8] = x;
        v[i * 8 + 2] = z;
        v[i * 8 + 4] = 1f;
        v[i * 8 + 6] = strength;
    }
}
