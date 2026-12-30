package com.wiggleplay.app.gl;

/**
 * The rocket thruster on the back of a truck: a nozzle and, while boosting, a flame. Both point towards -z from their
 * origin and are drawn in one flat colour each. Plain Java.
 */
public final class Thruster {

    /** Sides of the round shapes. */
    private static final int SIDES = 10;

    private Thruster() { }

    /** @return the nozzle: a short bell, a little wider at the back */
    public static MeshData nozzle() {
        return tube(0.11f, 0f, 0.16f, -0.28f);
    }

    /** @return the glowing disc inside the nozzle's mouth */
    public static MeshData glow() {
        return tube(0f, -0.26f, 0.13f, -0.27f);
    }

    /** @return the flame, a cone that starts in the nozzle's mouth */
    public static MeshData flame() {
        return tube(0.13f, -0.27f, 0f, -1.15f);
    }

    private static MeshData tube(float r0, float z0, float r1, float z1) {
        float[] v = new float[SIDES * 2 * 8];
        short[] ix = new short[SIDES * 6];
        int k = 0;
        for (int i = 0; i < SIDES; i++) {
            double a = 2.0 * Math.PI * i / SIDES;
            float c = (float) Math.cos(a), s = (float) Math.sin(a);
            put(v, i, c * r0, s * r0, z0, c, s);
            put(v, SIDES + i, c * r1, s * r1, z1, c, s);
            int j = (i + 1) % SIDES;
            ix[k++] = (short) i; ix[k++] = (short) (SIDES + i); ix[k++] = (short) (SIDES + j);
            ix[k++] = (short) i; ix[k++] = (short) (SIDES + j); ix[k++] = (short) j;
        }
        return new MeshData(true, new MeshData.Part[] {new MeshData.Part("thruster", -1, new float[] {0f, 0f, 0f},
                new float[] {0f, 0f, 0f, 1f}, new float[] {1f, 1f, 1f}, v, ix, SIDES * 2)});
    }

    private static void put(float[] v, int i, float x, float y, float z, float nx, float ny) {
        v[i * 8] = x;
        v[i * 8 + 1] = y;
        v[i * 8 + 2] = z;
        v[i * 8 + 3] = nx;
        v[i * 8 + 4] = ny;
    }
}
