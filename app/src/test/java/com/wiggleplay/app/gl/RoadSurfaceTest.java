package com.wiggleplay.app.gl;

import org.junit.Test;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

public class RoadSurfaceTest {

    @Test
    public void thePictureIsTheSameEveryTime() {
        byte[] a = RoadSurface.rgba();
        assertEquals(RoadSurface.SIZE * RoadSurface.SIZE * 4, a.length);
        assertArrayEquals(a, RoadSurface.rgba());
    }

    @Test
    public void mostlyFlatWithSomeCracksAndAFewPuddlePlaces() {
        byte[] a = RoadSurface.rgba();
        int flat = 0, dark = 0, puddle = 0, n = RoadSurface.SIZE * RoadSurface.SIZE;
        for (int i = 0; i < n; i++) {
            if (Math.abs((a[i * 4] & 0xFF) - 128) < 40 && Math.abs((a[i * 4 + 1] & 0xFF) - 128) < 40) flat++;
            if ((a[i * 4 + 3] & 0xFF) < 75) dark++;
            if ((a[i * 4 + 2] & 0xFF) > 0.66f * 255) puddle++;
        }
        assertTrue("flat " + flat / (float) n, flat > n * 0.7f);
        assertTrue("cracks " + dark / (float) n, dark > n * 0.005f && dark < n * 0.12f);
        assertTrue("puddles " + puddle / (float) n, puddle > n * 0.02f && puddle < n * 0.2f);
    }
}
