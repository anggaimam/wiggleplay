package com.wiggleplay.app.gl;

/**
 * The tiling picture of the road surface, made in code. Red and green hold the surface normal (x and z, 128 = flat), so
 * cracks and gravel catch the low sun without more triangles; blue is a slow noise that decides where the road is wet and
 * where puddles stand (the roughness map); alpha is the grain brightness (128 = unchanged, cracks are dark). Plain Java.
 */
public final class RoadSurface {

    /** Pixels per side (a power of two, so the texture can repeat and have mipmaps). */
    public static final int SIZE = 256;

    private RoadSurface() { }

    /** @return {@code SIZE * SIZE * 4} bytes, RGBA, the same every time */
    public static byte[] rgba() {
        float[] height = new float[SIZE * SIZE], shade = new float[SIZE * SIZE], wet = new float[SIZE * SIZE];
        for (int y = 0; y < SIZE; y++) {
            for (int x = 0; x < SIZE; x++) {
                float u = x / (float) SIZE, v = y / (float) SIZE;
                float gravel = noise(u, v, 64, 1) * 0.65f + noise(u, v, 128, 2) * 0.35f;
                // cracks: the borders between irregular cells, only where a slower noise lets them through
                float wu = u + (noise(u, v, 16, 3) - 0.5f) * 0.09f, wv = v + (noise(u, v, 16, 4) - 0.5f) * 0.09f;
                float crack = clamp(1f - border(wu, wv, 5) / 0.032f) * clamp((noise(u, v, 4, 5) - 0.55f) * 6f);
                int i = y * SIZE + x;
                height[i] = gravel * 0.55f - crack * 1.8f;
                shade[i] = 0.5f + (gravel - 0.5f) * 0.55f - crack * 0.33f;
                wet[i] = noise(u, v, 4, 6) * 0.65f + noise(u, v, 9, 7) * 0.25f + noise(u, v, 21, 8) * 0.1f;
            }
        }
        byte[] out = new byte[SIZE * SIZE * 4];
        for (int y = 0; y < SIZE; y++) {
            for (int x = 0; x < SIZE; x++) {
                int i = y * SIZE + x;
                float dx = height[y * SIZE + ((x + 1) & (SIZE - 1))] - height[y * SIZE + ((x - 1) & (SIZE - 1))];
                float dz = height[((y + 1) & (SIZE - 1)) * SIZE + x] - height[((y - 1) & (SIZE - 1)) * SIZE + x];
                out[i * 4] = b(0.5f - dx * 0.55f);
                out[i * 4 + 1] = b(0.5f - dz * 0.55f);
                out[i * 4 + 2] = b(wet[i]);
                out[i * 4 + 3] = b(shade[i]);
            }
        }
        return out;
    }

    private static byte b(float v) {
        return (byte) Math.round(clamp(v) * 255f);
    }

    private static float clamp(float v) {
        return v < 0f ? 0f : Math.min(1f, v);
    }

    private static float hash(int x, int y, int seed) {
        int h = x * 374761393 + y * 668265263 + seed * 1442695041;
        h = (h ^ (h >>> 13)) * 1274126177;
        return ((h ^ (h >>> 16)) & 0xFFFF) / 65535f;
    }

    /** Smooth noise with {@code cells} cells across the tile; it wraps at the edges. */
    private static float noise(float u, float v, int cells, int seed) {
        float x = u * cells, y = v * cells;
        int ix = (int) Math.floor(x), iy = (int) Math.floor(y);
        float fx = x - ix, fy = y - iy;
        fx = fx * fx * (3f - 2f * fx);
        fy = fy * fy * (3f - 2f * fy);
        int x0 = Math.floorMod(ix, cells), x1 = Math.floorMod(ix + 1, cells);
        int y0 = Math.floorMod(iy, cells), y1 = Math.floorMod(iy + 1, cells);
        float a = hash(x0, y0, seed) + (hash(x1, y0, seed) - hash(x0, y0, seed)) * fx;
        float c = hash(x0, y1, seed) + (hash(x1, y1, seed) - hash(x0, y1, seed)) * fx;
        return a + (c - a) * fy;
    }

    /** Distance to the border between the two nearest of {@code cells} x {@code cells} jittered points (0 on a border). */
    private static float border(float u, float v, int cells) {
        float x = u * cells, y = v * cells;
        int ix = (int) Math.floor(x), iy = (int) Math.floor(y);
        float first = 9f, second = 9f;
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                int cx = Math.floorMod(ix + i, cells), cy = Math.floorMod(iy + j, cells);
                float px = ix + i + hash(cx, cy, 11), py = iy + j + hash(cx, cy, 12);
                float d = (float) Math.hypot(px - x, py - y);
                if (d < first) {
                    second = first;
                    first = d;
                } else if (d < second) {
                    second = d;
                }
            }
        }
        return (second - first) / cells * 5f;
    }
}
