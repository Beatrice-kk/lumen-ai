package com.subhashh.lumen.ai

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CutoutHitTest {
    @Test fun foregroundAndBackgroundInTheSameMaskAreDistinct() {
        val mask = floatArrayOf(0.82f, 0.3f, 0f, 0.5f)

        assertTrue(subjectAt(mask, 0.25f, 0.25f))
        assertFalse(subjectAt(mask, 0.75f, 0.25f))
        assertFalse(subjectAt(mask, 0.25f, 0.75f))
        assertFalse(subjectAt(mask, 0.75f, 0.75f))
    }

    @Test fun invalidAndOutsideCoordinatesDoNotHitAnEdgePixel() {
        val mask = floatArrayOf(1f, 1f, 1f, 1f)

        assertFalse(subjectAt(mask, -0.01f, 0.5f))
        assertFalse(subjectAt(mask, 0.5f, 1f))
        assertFalse(subjectAt(mask, Float.NaN, 0.5f))
        assertFalse(subjectAt(floatArrayOf(1f, 1f), 0.5f, 0.5f))
    }
}
