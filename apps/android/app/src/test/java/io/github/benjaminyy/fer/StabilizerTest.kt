package io.github.benjaminyy.fer

import org.junit.Assert.*
import org.junit.Test

class StabilizerTest {
    private fun one(k: Int, v: Float = .86f) = FloatArray(8) { if (it == k) v else (1 - v) / 7 }

    @Test fun hysteresisHoldsLabelUntilThreeConsistentFrames() {
        val s = Stabilizer()
        repeat(5) { s.update(one(4)) }
        assertEquals(4, s.update(one(5)).index)          // a single different frame never flips the label
        var r = s.update(one(5))
        repeat(8) { r = s.update(one(5)) }
        assertEquals(5, r.index); assertEquals(1, s.switches)
    }
    @Test fun flickeringInputDoesNotFlipLabel() {
        val s = Stabilizer()
        repeat(40) { i -> s.update(one(if (i % 2 == 0) 4 else 5)) }
        assertTrue("flip count " + s.switches, s.switches <= 1)
    }
    @Test fun lowConfidenceShowsRecognisingOrNeutral() {
        val flat = FloatArray(8) { 1f / 8 }
        assertEquals(Stabilizer.State.UNCERTAIN, Stabilizer().single(flat).state)
        val weak = floatArrayOf(.05f, .02f, .03f, .05f, .40f, .05f, .05f, .35f)
        val r = Stabilizer().single(weak)
        assertEquals(EmotionArt.NEUTRAL, r.index); assertEquals("平静", Stabilizer.headline(r))
    }
    @Test fun friendlyLabels() {
        assertEquals("有点开心", EmotionArt.friendly(4, .5f))
        assertEquals("开心", EmotionArt.friendly(4, .7f))
        assertEquals("很开心", EmotionArt.friendly(4, .9f))
        assertEquals("平静", EmotionArt.friendly(EmotionArt.NEUTRAL, .9f))
    }
    @Test fun missingFaceResets() {
        val s = Stabilizer(); s.update(one(4))
        assertEquals(-1, s.update(null).index)
        assertEquals(5, s.update(one(5)).index)
    }
}
