package io.github.benjaminyy.fer

import org.junit.Assert.*
import org.junit.Test

class SessionLogTest {
    @Test fun missingFaceBreaksTransitions() {
        val log=SessionLog("camera","test",0)
        log.add(floatArrayOf(1f,0f,0f,0f,0f,0f,0f),0)
        log.add(null,500)
        log.add(floatArrayOf(0f,0f,0f,0f,0f,0f,1f),1000)
        val s=log.summary()
        assertEquals(2,s.n);assertEquals(0,s.switches);assertNull(s.stability)
        assertEquals(1f,s.means.sum(),0.0001f)
    }
    @Test fun samplingAndDistributionChanges() {
        val log=SessionLog("camera","test",0)
        assertTrue(log.add(floatArrayOf(1f,0f,0f,0f,0f,0f,0f),0))
        assertFalse(log.add(FloatArray(7){1f},100))
        log.add(floatArrayOf(0f,0f,0f,1f,0f,0f,0f),500)
        val s=log.summary()
        assertEquals(1,s.switches);assertEquals(0f,s.stability!!,0.0001f)
        assertEquals(1f,s.confidence,0.0001f)
    }
    @Test fun photoHasNoStability() {
        val log=SessionLog("photo","test",0)
        log.add(floatArrayOf(0f,0f,0f,0f,0f,0f,1f),0,true)
        assertEquals(1,log.summary().n);assertNull(log.summary().stability)
    }
    @Test(expected=IllegalArgumentException::class) fun wrongClassCountIsRejected() {
        SessionLog("photo","test",0).add(FloatArray(8){1f},0)
    }
}
