package io.github.benjaminyy.fer

import org.junit.Assert.*
import org.junit.Test

class SessionLogTest {
    @Test fun longSessionsKeepSummaryWorkBounded() {
        val log=SessionLog("camera","test",0)
        repeat(10000) { i -> log.add(if(i%2==0)floatArrayOf(1f,0f,0f,0f,0f,0f,0f,0f) else floatArrayOf(0f,0f,0f,0f,0f,0f,0f,1f),i*500L) }
        val start=System.nanoTime()
        repeat(20000) { assertEquals(10000,log.summary().n) }
        val ms=(System.nanoTime()-start)/1000000
        assertEquals(9999,log.summary().switches)
        assertEquals(.5f,log.summary().means[0],.0001f)
        assertEquals(.5f,log.summary().means[7],.0001f)
        println("SESSION_SUMMARY_10000_SAMPLES_20000_READS_MS="+ms)
        assertTrue("Summary cost scales with session length",ms<2000)
    }
    @Test fun missingFaceBreaksTransitions() {
        val log=SessionLog("camera","test",0)
        log.add(floatArrayOf(1f,0f,0f,0f,0f,0f,0f,0f),0)
        log.add(null,500)
        log.add(floatArrayOf(0f,0f,0f,0f,0f,0f,0f,1f),1000)
        val s=log.summary()
        assertEquals(2,s.n);assertEquals(0,s.switches);assertNull(s.stability)
        assertEquals(1f,s.means.sum(),0.0001f)
    }
    @Test fun samplingAndDistributionChanges() {
        val log=SessionLog("camera","test",0)
        assertTrue(log.add(floatArrayOf(1f,0f,0f,0f,0f,0f,0f,0f),0))
        assertFalse(log.add(FloatArray(8){1f},100))
        log.add(floatArrayOf(0f,0f,0f,1f,0f,0f,0f,0f),500)
        val s=log.summary()
        assertEquals(1,s.switches);assertEquals(0f,s.stability!!,0.0001f)
        assertEquals(1f,s.confidence,0.0001f)
    }
    @Test fun labelFlipsAreCountedFromShownLabels() {
        val log=SessionLog("camera","test",0)
        val p=floatArrayOf(.1f,.1f,.1f,.1f,.3f,.1f,.1f,.1f)
        for(i in 0 until 60) log.add(p,i*500L,label=if(i<30)4 else 7)
        assertEquals(1,log.summary().labelSwitches)
        assertEquals(2f,log.summary().flipsPerMin!!,.01f)
        assertTrue(log.narrative().contains("开心"))
    }
    @Test fun photoHasNoStability() {
        val log=SessionLog("photo","test",0)
        log.add(floatArrayOf(0f,0f,0f,0f,0f,0f,0f,1f),0,true)
        assertEquals(1,log.summary().n);assertNull(log.summary().stability)
    }
    @Test(expected=IllegalArgumentException::class) fun wrongClassCountIsRejected() {
        SessionLog("photo","test",0).add(FloatArray(7){1f},0)
    }
}
