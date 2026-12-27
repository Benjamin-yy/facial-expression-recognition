package io.github.benjaminyy.fer

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import kotlin.math.abs

/** 4.0: the Android motion layer must reproduce the Python reference (apps/shared/motion-fixtures.json). */
@RunWith(RobolectricTestRunner::class)
@Config(sdk=[28])
class MotionExplainerTest {
    private fun run(kind: String, frames: Int = 8): MotionExplainer.Result {
        val m = MotionExplainer(); var r = m.result()
        for (f in 0 until frames) r = m.update(MotionExplainer.syntheticPatch(kind, f), f / 15.0)
        return r
    }
    @Test fun matchesPythonReference() {
        val fx = JSONObject(javaClass.classLoader!!.getResource("motion-fixtures.json").readText())
        val keys = fx.getJSONArray("keys"); assertEquals(MotionExplainer.KEYS, List(keys.length()) { keys.getString(it) })
        val cases = fx.getJSONObject("cases"); var worst = 0.0
        for (kind in cases.keys()) {
            val want = cases.getJSONObject(kind); val r = run(kind)
            assertTrue(r.ready)
            val reg = want.getJSONArray("regions")
            for (i in 0 until 12) { assertTrue(r.regions[i].isFinite()); worst = maxOf(worst, abs(r.regions[i] - reg.getDouble(i))) }
            worst = maxOf(worst, abs(r.head - want.getDouble("head")) / 10)
        }
        println("ANDROID_MOTION_MATCHES_REFERENCE max_abs_diff=$worst")
        assertTrue("differs from reference: $worst", worst < 1e-4)
    }
    @Test fun headMotionIsCompensatedAndLocalMotionFound() {
        val head = run("head"); assertTrue(head.headLarge); assertTrue(head.regions.max() < MotionExplainer.MOVE)
        val mouth = run("mouth"); assertTrue(mouth.groups[3] >= MotionExplainer.MOVE); assertTrue(mouth.groups[0] < MotionExplainer.MOVE)
        val brow = run("brow"); assertTrue(brow.groups[0] >= MotionExplainer.MOVE); assertTrue(brow.groups[3] < MotionExplainer.MOVE)
        val still = run("still"); assertEquals(0.0, still.regions.max(), 1e-9)
        assertTrue(MotionExplainer.isMicro(6, false, mouth)); assertFalse(MotionExplainer.isMicro(6, false, still)); assertFalse(MotionExplainer.isMicro(3, false, mouth))
        assertTrue(MotionExplainer.explain(3, false, mouth).contains("符合常见的嘴角上扬"))
        assertTrue(MotionExplainer.explain(6, false, mouth).startsWith("微动"))
        assertTrue(MotionExplainer.explain(3, false, head).contains("头部移动较大"))
    }
    @Test fun gapAndFaceLossReset() {
        val m = MotionExplainer()
        m.update(MotionExplainer.syntheticPatch("mouth", 0), 0.0); m.update(MotionExplainer.syntheticPatch("mouth", 1), 0.07)
        assertTrue(m.result().ready)
        assertFalse(m.update(MotionExplainer.syntheticPatch("mouth", 2), 2.0).ready)   // long gap: no stale pair
        assertFalse(m.update(null, 2.1).ready)
    }
    @Test fun sessionExportsCarryOptionalMotionColumns() {
        val log = SessionLog("camera", "test", 0)
        val p = FloatArray(7) { if (it == 6) 1f else 0f }
        log.add(p, 0, true, 6)
        assertFalse(log.csv().contains("motion_brow_l"))
        log.add(p, 500, true, 6, DoubleArray(13) { if (it == 10) .8 else .01 }, true)
        val csv = log.csv(); assertTrue(csv.contains("motion_brow_l") && csv.contains("head_motion,micro"))
        assertEquals(1, log.motionSummary().micro); assertEquals(1, log.snapshot().motionSummary().micro)
        assertTrue(log.narrative().contains("微动"))
        val json = JSONObject(log.json()); assertEquals("4.0", json.getString("version"))
        assertEquals(1, json.getJSONArray("timeline").getJSONObject(1).getInt("mi"))
        assertFalse(json.getJSONArray("timeline").getJSONObject(0).has("m"))
    }
}
