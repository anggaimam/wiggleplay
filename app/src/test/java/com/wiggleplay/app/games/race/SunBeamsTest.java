package com.wiggleplay.app.games.race;

import com.wiggleplay.app.gl.MeshData;

import org.junit.Test;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

public class SunBeamsTest {

    @Test
    public void aBeamIsSoftAtItsEdgesAndRisesTowardsTheSun() {
        MeshData.Part p = SunBeams.ribbon(10f, -5f, 1f, 0f, 0.25f, 1f);
        assertEquals(15, p.vertexCount);
        float lowest = 99f, highest = -99f;
        for (int col = 0; col < 5; col++) {
            for (int row = 0; row < 3; row++) {
                int i = (col * 3 + row) * 8;
                float strength = p.vertices[i + 6];
                if (col == 0 || col == 4 || row != 1) assertEquals(0f, strength, 0f);
                else assertTrue(strength > 0f && strength <= SunBeams.STRENGTH);
                if (row == 0) {
                    lowest = Math.min(lowest, p.vertices[i + 1]);
                    highest = Math.max(highest, p.vertices[i + 1]);
                }
            }
        }
        assertTrue(lowest >= 0f && highest > 3f);
    }
}
