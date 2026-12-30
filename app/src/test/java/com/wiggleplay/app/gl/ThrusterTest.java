package com.wiggleplay.app.gl;

import org.junit.Test;

import static org.junit.Assert.assertTrue;

public class ThrusterTest {

    @Test
    public void everyShapePointsBackwardsAndStaysSmall() {
        for (MeshData m : new MeshData[] {Thruster.nozzle(), Thruster.glow(), Thruster.flame()}) {
            MeshData.Part p = m.parts[0];
            assertTrue(p.indices.length / 3 <= 20);
            for (int i = 0; i < p.vertexCount; i++) assertTrue(p.vertices[i * 8 + 2] <= 0f);
            for (short ix : p.indices) assertTrue(ix >= 0 && ix < p.vertexCount);
        }
    }
}
