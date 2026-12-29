package com.wiggleplay.app.games.race;

import com.wiggleplay.app.gl.MeshData;
import com.wiggleplay.app.gl.StaticBatcher;

import java.util.List;
import java.util.Map;

/**
 * Baked soft shadows (T-29R R2, remade for the low sun): a contact shadow round the foot of every prop and, for the tall
 * ones, a long shadow cast away from a sun 14 degrees above the horizon. The meshes follow the ground (and lie on the road
 * where a shadow crosses it); they are drawn with multiply blending, and each vertex's {@code u} is its strength. Plain Java.
 */
public final class PropShadows {

    /** Segments of a contact disc and of a cast shadow's length; the lift above the ground. */
    public static final int SEGMENTS = 10, ROWS = 6;
    public static final float LIFT = 0.07f, DISC = 1.35f, MIN_TALL = 2f, CAST_LENGTH = 2.6f, MAX_CAST = 14f,
            CAST_WIDTH = 0.6f, MIN_REACH = 0.4f;
    private static final float CONTACT = 0.85f, CAST = 0.7f;

    private PropShadows() { }

    /**
     * Makes the shadows of a set of props.
     * @param terrain the ground
     * @param props the props
     * @param library receives the meshes (world space), names {@code shd_<n>}
     * @param out receives the placements (identity matrix)
     * @return the number of triangles
     */
    public static int build(Terrain terrain, List<PropScatter.Instance> props, Map<String, MeshData> library,
                            List<StaticBatcher.Placement> out) {
        float[] sun = terrain.sunToward();
        float[] ident = new float[16];
        com.wiggleplay.app.gl.Mat4.identity(ident);
        int tris = 0, n = 0;
        for (PropScatter.Instance p : props) {
            float reach = PropMeshes.reach(p.kind) * p.scale;
            if (reach < MIN_REACH || p.kind == PropMeshes.DRY_GRASS || p.kind == PropMeshes.PEBBLES
                    || p.kind == PropMeshes.DOCK || p.kind == PropMeshes.GRASS || p.kind == PropMeshes.WILDFLOWERS
                    || p.kind == PropMeshes.DUST_PEBBLES) continue;
            float r = Math.max(p.footprint, reach * 0.6f) * DISC;
            tris += add(library, out, ident, "shd_" + n++, contact(terrain, p.x, p.z, r), p.x, p.z);
            float height = PropMeshes.height(p.kind) * p.scale;
            if (height > MIN_TALL) {
                float len = Math.min(MAX_CAST, height * CAST_LENGTH);
                float half = Math.max(0.3f, CAST_WIDTH * Math.min(p.footprint, 4f));
                tris += add(library, out, ident, "shd_" + n++, cast(terrain, p.x, p.z, -sun[0], -sun[1], len, half), p.x, p.z);
            }
        }
        return tris;
    }

    private static int add(Map<String, MeshData> library, List<StaticBatcher.Placement> out, float[] ident, String name,
                           MeshData.Part part, float cx, float cz) {
        library.put(name, new MeshData(true, new MeshData.Part[] {part}));
        out.add(new StaticBatcher.Placement(name, ident, (int) Math.floor(cx / 10f), (int) Math.floor(cz / 10f)));
        return part.indices.length / 3;
    }

    /** A disc: full strength in the middle, soft to nothing at the rim. */
    private static MeshData.Part contact(Terrain terrain, float cx, float cz, float r) {
        float[] v = new float[(1 + 2 * SEGMENTS) * 8];
        short[] ix = new short[SEGMENTS * 9];
        put(v, 0, terrain, cx, cz, CONTACT);
        for (int i = 0; i < SEGMENTS; i++) {
            double t = 2.0 * Math.PI * i / SEGMENTS;
            float c = (float) Math.cos(t), s = (float) Math.sin(t);
            put(v, 1 + i, terrain, cx + c * r * 0.55f, cz + s * r * 0.55f, CONTACT * 0.8f);
            put(v, 1 + SEGMENTS + i, terrain, cx + c * r, cz + s * r, 0f);
        }
        int k = 0;
        for (int i = 0; i < SEGMENTS; i++) {
            int i2 = (i + 1) % SEGMENTS;
            int in = 1 + i, in2 = 1 + i2, o = 1 + SEGMENTS + i, o2 = 1 + SEGMENTS + i2;
            ix[k++] = 0; ix[k++] = (short) in2; ix[k++] = (short) in;
            ix[k++] = (short) in; ix[k++] = (short) o2; ix[k++] = (short) o;
            ix[k++] = (short) in; ix[k++] = (short) in2; ix[k++] = (short) o2;
        }
        return part(v, ix);
    }

    /** A long strip along (dx, dz) from the prop's foot, soft at both sides, fading out towards its tip. */
    private static MeshData.Part cast(Terrain terrain, float cx, float cz, float dx, float dz, float len, float half) {
        float[] across = {-1f, -0.45f, 0.45f, 1f};
        float[] v = new float[(ROWS + 1) * 4 * 8];
        short[] ix = new short[ROWS * 3 * 6];
        float px = -dz, pz = dx;
        for (int row = 0; row <= ROWS; row++) {
            float f = row / (float) ROWS;
            float strength = row == ROWS ? 0f : CAST * (1f - 0.6f * f);
            float w = half * (1f + 0.25f * f);
            for (int a = 0; a < 4; a++) {
                float x = cx + dx * len * f + px * w * across[a], z = cz + dz * len * f + pz * w * across[a];
                put(v, row * 4 + a, terrain, x, z, a == 0 || a == 3 ? 0f : strength);
            }
        }
        int k = 0;
        for (int row = 0; row < ROWS; row++) {
            for (int a = 0; a < 3; a++) {
                int i = row * 4 + a;
                ix[k++] = (short) i; ix[k++] = (short) (i + 4); ix[k++] = (short) (i + 5);
                ix[k++] = (short) i; ix[k++] = (short) (i + 5); ix[k++] = (short) (i + 1);
            }
        }
        return part(v, ix);
    }

    private static void put(float[] v, int i, Terrain terrain, float x, float z, float strength) {
        float y = terrain.surface(x, z);
        if (terrain.distance(x, z) < Terrain.SIDEWALK_FROM) y = Math.max(y, 0f);   // on the road, not under it
        v[i * 8] = x;
        v[i * 8 + 1] = y + LIFT;
        v[i * 8 + 2] = z;
        v[i * 8 + 4] = 1f;
        v[i * 8 + 6] = strength;
    }

    private static MeshData.Part part(float[] v, short[] ix) {
        return new MeshData.Part("shadow", -1, new float[] {0f, 0f, 0f}, new float[] {0f, 0f, 0f, 1f},
                new float[] {1f, 1f, 1f}, v, ix, v.length / 8);
    }
}
