package com.wiggleplay.app.games.race;

import com.wiggleplay.app.gl.Mat4;
import com.wiggleplay.app.gl.MeshData;
import com.wiggleplay.app.gl.StaticBatcher;

import java.util.List;
import java.util.Map;

/**
 * Sunbeams across the road: thin upright ribbons that slope down along the sun's 14-degree light and cut through the low
 * mist. Each vertex's {@code u} is its strength; the middle is brightest and every edge is zero. Plain Java.
 */
public final class SunBeams {

    /** Metres of road between beams, the length of a beam over the ground, its height, and its strength. */
    public static final float SPACING = 34f, LENGTH = 26f, HEIGHT = 2.2f, STRENGTH = 0.22f;

    private SunBeams() { }

    /**
     * Makes the beams of a track.
     * @param track the road
     * @param sunX the direction towards the sun over the ground, x (unit with sunZ)
     * @param sunZ the same, z
     * @param slope how much a beam rises per metre towards the sun
     * @param library receives the meshes (world space), names {@code beam_<n>}
     * @param out receives the placements
     * @return the number of beams
     */
    public static int build(TrackSpline track, float sunX, float sunZ, float slope, Map<String, MeshData> library,
                            List<StaticBatcher.Placement> out) {
        float[] ident = new float[16];
        Mat4.identity(ident);
        float[] c = new float[3];
        int n = 0;
        for (float s = SPACING * 0.5f; s < track.length(); s += SPACING * (n % 3 == 1 ? 1.4f : 0.85f)) {
            track.sample(s, c);
            String name = "beam_" + n;
            MeshData.Part part = ribbon(c[0], c[1], sunX, sunZ, slope, 1f - 0.25f * (n % 3));
            library.put(name, new MeshData(true, new MeshData.Part[] {part}));
            out.add(new StaticBatcher.Placement(name, ident, (int) Math.floor(c[0] / 10f), (int) Math.floor(c[1] / 10f)));
            n++;
        }
        return n;
    }

    /** A ribbon over the road point (cx, cz): 5 columns along its length by 3 rows up, soft at every edge. */
    static MeshData.Part ribbon(float cx, float cz, float sunX, float sunZ, float slope, float size) {
        float[] v = new float[5 * 3 * 8];
        short[] ix = new short[4 * 2 * 6];
        for (int col = 0; col < 5; col++) {
            float along = (col / 4f - 0.35f) * LENGTH;        // towards the sun
            float y = Math.max(0f, 0.4f + along * slope);
            float strength = col == 0 || col == 4 ? 0f : STRENGTH * size;
            for (int row = 0; row < 3; row++) {
                int i = (col * 3 + row) * 8;
                v[i] = cx + sunX * along;
                v[i + 1] = y + row * 0.5f * HEIGHT * size;
                v[i + 2] = cz + sunZ * along;
                v[i + 4] = 1f;
                v[i + 6] = row == 1 ? strength : 0f;
            }
        }
        int k = 0;
        for (int col = 0; col < 4; col++) {
            for (int row = 0; row < 2; row++) {
                int a = col * 3 + row;
                ix[k++] = (short) a; ix[k++] = (short) (a + 3); ix[k++] = (short) (a + 4);
                ix[k++] = (short) a; ix[k++] = (short) (a + 4); ix[k++] = (short) (a + 1);
            }
        }
        return new MeshData.Part("beam", -1, new float[] {0f, 0f, 0f}, new float[] {0f, 0f, 0f, 1f},
                new float[] {1f, 1f, 1f}, v, ix, 15);
    }
}
