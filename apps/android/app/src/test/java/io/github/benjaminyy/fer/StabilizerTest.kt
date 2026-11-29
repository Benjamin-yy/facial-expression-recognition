package io.github.benjaminyy.fer
import org.junit.Assert.*
import org.junit.Test
class StabilizerTest {
    private fun one(k:Int)=FloatArray(7){if(it==k).88f else .02f}
    @Test fun shortNoiseDoesNotChangeShownLabel() {
        val s=Stabilizer();repeat(5){s.update(one(3))}
        assertEquals(3,s.update(one(4)).index)
        var r=s.update(one(4));repeat(10){r=s.update(one(4))}
        assertEquals(4,r.index);assertEquals(1,s.switches)
    }
    @Test fun everyHeadlineUsesOneOfTheSevenExactNames() {
        for(k in 0..6)for(score in listOf(.3f,.7f,.95f)) {
            val p=FloatArray(7){if(it==k)score else (1-score)/6}
            val r=Stabilizer().single(p)
            assertTrue(Stabilizer.headline(r) in EmotionArt.ZH)
            assertEquals(EmotionArt.ZH[k],EmotionArt.friendly(k,score))
        }
    }
    @Test fun weakScoresAreNotOverriddenByNeutral() {
        val r=Stabilizer().single(floatArrayOf(.05f,.03f,.04f,.4f,.08f,.05f,.35f))
        assertEquals(3,r.index);assertEquals("开心",Stabilizer.headline(r))
    }
    @Test fun noFaceResetsState() {
        val s=Stabilizer();s.update(one(3));assertEquals(-1,s.update(null).index)
        assertEquals(4,s.update(one(4)).index)
    }
    @Test(expected=IllegalArgumentException::class) fun eightClassesCannotEnterThePipeline() {
        Stabilizer().update(FloatArray(8){1f})
    }
}
