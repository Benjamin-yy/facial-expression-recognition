package io.github.benjaminyy.fer

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * 灵犀 EmoNexus 4.0 · 运动解释层（实验）. Pure Kotlin, same algorithm as apps/windows/motion_layer.py and docs/motion.js,
 * checked against apps/shared/motion-fixtures.json. Inspired by M2E (arXiv:2612.39371) but NOT its trained SVM:
 * no learned model and no micro-expression classifier. It measures head-compensated local motion of the face over ~0.5 s
 * in 12 FACS-style regions and turns it into a rule-based hint next to the unchanged 7-class model output.
 */
class MotionExplainer {
    data class Result(val ready: Boolean, val regions: DoubleArray, val groups: DoubleArray, val head: Double, val headLarge: Boolean)

    companion object {
        const val P = 64
        const val CELL = 4
        const val GRID = P / CELL
        val EYE_L = doubleArrayOf(20.0, 24.0)
        val EYE_R = doubleArrayOf(44.0, 24.0)
        const val WINDOW_S = 0.5
        const val MAX_GAP_S = 0.6
        const val NOISE = 0.12
        const val SAT = 1.2
        const val MOVE = 0.25
        const val HEAD_MAX = 6.0
        const val TEX = 4.0
        const val CLAMP = 3.0
        /** key, 中文, x0, y0, x1, y1 in patch pixels (end exclusive); left/right as seen in the shown image. */
        val REGIONS = listOf(
            arrayOf<Any>("brow_l", "左眉", 6, 8, 30, 19), arrayOf<Any>("brow_r", "右眉", 34, 8, 58, 19),
            arrayOf<Any>("eye_l", "左眼", 8, 19, 30, 29), arrayOf<Any>("eye_r", "右眼", 34, 19, 56, 29),
            arrayOf<Any>("nose", "鼻", 24, 27, 40, 42), arrayOf<Any>("cheek_l", "左颊", 4, 29, 23, 44), arrayOf<Any>("cheek_r", "右颊", 41, 29, 60, 44),
            arrayOf<Any>("mouth_l", "左嘴角", 10, 41, 25, 55), arrayOf<Any>("mouth_r", "右嘴角", 39, 41, 54, 55),
            arrayOf<Any>("lip_u", "上唇", 25, 39, 39, 46), arrayOf<Any>("lip_d", "下唇", 25, 46, 39, 54), arrayOf<Any>("chin", "下巴", 18, 54, 46, 63),
        )
        val KEYS = REGIONS.map { it[0] as String }
        val REGION_ZH = REGIONS.map { it[1] as String }
        val GROUP_ZH = listOf("眉", "眼", "鼻颊", "嘴")
        val GROUP_MEMBERS = listOf(intArrayOf(0, 1), intArrayOf(2, 3), intArrayOf(4, 5, 6), intArrayOf(7, 8, 9, 10, 11))
        private val EXPECT = listOf(listOf(0, 1, 3), listOf(2, 3), listOf(0, 1, 3), listOf(3, 2, 1), listOf(0, 3), listOf(0, 1, 3), emptyList())
        private val PHRASE = listOf("皱眉、眼睑收紧或抿嘴", "皱鼻、上唇上提", "抬眉聚眉、睁眼或嘴角横拉", "嘴角上扬、脸颊上提", "眉内侧上扬、嘴角下拉", "抬眉、睁眼、张嘴", "")
        private val CLASS_ZH = listOf("生气", "厌恶", "恐惧", "开心", "悲伤", "惊讶", "平静")
        private val LO = IntArray(GRID) { max(1, it * CELL - 1) }
        private val HI = IntArray(GRID) { min(P - 1, it * CELL + CELL + 1) }
        private val CENTER = DoubleArray(GRID) { it * CELL + CELL / 2.0 }
        private val MASKS: List<IntArray> = REGIONS.map { r ->
            val x0 = r[2] as Int; val y0 = r[3] as Int; val x1 = r[4] as Int; val y1 = r[5] as Int
            val cells = ArrayList<Int>()
            for (j in 0 until GRID) for (i in 0 until GRID)
                if (CENTER[j] >= y0 && CENTER[j] < y1 && CENTER[i] >= x0 && CENTER[i] < x1) cells += j * GRID + i
            cells.toIntArray()
        }

        fun eyesFromBox(x: Float, y: Float, w: Float, h: Float) = floatArrayOf(x + .31f * w, y + .38f * h, x + .69f * w, y + .38f * h)

        /** Image -> patch affine [a, b, tx, c, d, ty] (patch = [[a,b],[c,d]]·img + t) placing the eyes on EYE_L / EYE_R, or null. */
        fun patchTransform(e1x: Double, e1y: Double, e2x: Double, e2y: Double): DoubleArray? {
            val swap = e2x < e1x || (e2x == e1x && e2y < e1y)
            val ax = if (swap) e2x else e1x; val ay = if (swap) e2y else e1y
            val bx = if (swap) e1x else e2x; val by = if (swap) e1y else e2y
            val d = hypot(bx - ax, by - ay)
            if (!(d >= 4)) return null
            val s = (EYE_R[0] - EYE_L[0]) / d
            val c = (bx - ax) / d * s; val si = (by - ay) / d * s
            return doubleArrayOf(c, si, EYE_L[0] - (c * ax + si * ay), -si, c, EYE_L[1] - (-si * ax + c * ay))
        }

        fun prepare(gray: DoubleArray): DoubleArray {
            val h = DoubleArray(P * P); val o = DoubleArray(P * P)
            fun at(y: Int, x: Int) = gray[y * P + x.coerceIn(0, P - 1)]
            for (y in 0 until P) for (x in 0 until P) h[y * P + x] = (at(y, x - 1) + 2 * at(y, x) + at(y, x + 1)) / 4
            fun hv(y: Int, x: Int) = h[y.coerceIn(0, P - 1) * P + x]
            for (y in 0 until P) for (x in 0 until P) o[y * P + x] = (hv(y - 1, x) + 2 * hv(y, x) + hv(y + 1, x)) / 4
            return o
        }

        private fun solve4(a: Array<DoubleArray>, b: DoubleArray): DoubleArray? {
            val m = Array(4) { r -> DoubleArray(5) { c -> if (c < 4) a[r][c] else b[r] } }
            for (i in 0 until 4) {
                var piv = i
                for (r in i + 1 until 4) if (abs(m[r][i]) > abs(m[piv][i])) piv = r
                if (abs(m[piv][i]) < 1e-9) return null
                val t = m[i]; m[i] = m[piv]; m[piv] = t
                for (r in 0 until 4) if (r != i) { val f = m[r][i] / m[i][i]; for (c in i until 5) m[r][c] -= f * m[i][c] }
            }
            return DoubleArray(4) { m[it][4] / m[it][it] }
        }

        private fun fit(u: DoubleArray, v: DoubleArray, w: DoubleArray): DoubleArray {
            var sw = 0.0; var nz = 0; var sxx = 0.0; var sx = 0.0; var sy = 0.0; var b0 = 0.0; var b1 = 0.0; var su = 0.0; var sv = 0.0
            for (k in 0 until GRID * GRID) {
                val wk = w[k]; if (!(wk > 0)) continue
                val x = CENTER[k % GRID] - P / 2.0; val y = CENTER[k / GRID] - P / 2.0
                sw += wk; nz++; sxx += wk * (x * x + y * y); sx += wk * x; sy += wk * y
                b0 += wk * (x * u[k] + y * v[k]); b1 += wk * (-y * u[k] + x * v[k]); su += wk * u[k]; sv += wk * v[k]
            }
            if (sw <= 0) return DoubleArray(4)
            if (nz >= 8) solve4(arrayOf(doubleArrayOf(sxx, 0.0, sx, sy), doubleArrayOf(0.0, sxx, -sy, sx), doubleArrayOf(sx, -sy, sw, 0.0), doubleArrayOf(sy, sx, 0.0, sw)),
                doubleArrayOf(b0, b1, su, sv))?.let { return it }
            return doubleArrayOf(0.0, 0.0, su / sw, sv / sw)
        }

        /** Prepared patches a (earlier) and b (later) -> 12 region residuals followed by head motion (13 values). */
        fun pairMotion(a: DoubleArray, b: DoubleArray): DoubleArray {
            val n = P * P
            val gx = DoubleArray(n); val gy = DoubleArray(n); val gt = DoubleArray(n)
            var ma = 0.0; var mb = 0.0
            for (k in 0 until n) { ma += a[k]; mb += b[k] }
            ma /= n; mb /= n
            for (y in 0 until P) for (x in 0 until P) {
                val k = y * P + x
                if (x > 0 && x < P - 1) gx[k] = (b[k + 1] - b[k - 1] + a[k + 1] - a[k - 1]) * 0.25
                if (y > 0 && y < P - 1) gy[k] = (b[k + P] - b[k - P] + a[k + P] - a[k - P]) * 0.25
                gt[k] = (b[k] - mb) - (a[k] - ma)
            }
            val cN = GRID * GRID
            val u = DoubleArray(cN); val v = DoubleArray(cN); val w = DoubleArray(cN)
            for (j in 0 until GRID) for (i in 0 until GRID) {
                var sxx = 0.0; var sxy = 0.0; var syy = 0.0; var sxt = 0.0; var syt = 0.0
                for (y in LO[j] until HI[j]) for (x in LO[i] until HI[i]) {
                    val k = y * P + x; val X = gx[k]; val Y = gy[k]; val T = gt[k]
                    sxx += X * X; sxy += X * Y; syy += Y * Y; sxt += X * T; syt += Y * T
                }
                val cnt = ((HI[j] - LO[j]) * (HI[i] - LO[i])).toDouble()
                sxx /= cnt; sxy /= cnt; syy /= cnt; sxt /= cnt; syt /= cnt
                val tr = sxx + syy
                if (tr < TEX) continue
                val det = sxx * syy - sxy * sxy
                val lam = tr / 2 - sqrt(max(0.0, (sxx - syy) * (sxx - syy) / 4 + sxy * sxy))
                val uu: Double; val vv: Double; val ww: Double
                if (lam > 0.05 * tr && det > 1e-9) { uu = (-syy * sxt + sxy * syt) / det; vv = (sxy * sxt - sxx * syt) / det; ww = 1.0 }
                else { uu = -sxt / tr; vv = -syt / tr; ww = 0.5 }
                val c = j * GRID + i
                u[c] = uu.coerceIn(-CLAMP, CLAMP); v[c] = vv.coerceIn(-CLAMP, CLAMP); w[c] = ww
            }
            fun residual(p: DoubleArray) = DoubleArray(cN) { k ->
                val x = CENTER[k % GRID] - P / 2.0; val y = CENTER[k / GRID] - P / 2.0
                hypot(u[k] - (p[0] * x - p[1] * y + p[2]), v[k] - (p[1] * x + p[0] * y + p[3]))
            }
            var p = fit(u, v, w); var res = residual(p)
            val valid = (0 until cN).filter { w[it] > 0 }.map { res[it] }.sorted()
            if (valid.isNotEmpty()) {
                val thr = max(0.25, 2.5 * valid[(valid.size - 1) / 2])
                val w2 = DoubleArray(cN) { if (res[it] <= thr) w[it] else 0.0 }
                p = fit(u, v, w2); res = residual(p)
            }
            val out = DoubleArray(13)
            for (r in 0 until 12) { var s = 0.0; for (k in MASKS[r]) if (w[k] > 0) s += max(0.0, res[k] - NOISE); out[r] = s / MASKS[r].size }
            out[12] = hypot(p[2], p[3]) + 20 * hypot(p[0], p[1])
            return out
        }

        fun isMicro(k: Int, uncertain: Boolean, m: Result?): Boolean =
            m != null && m.ready && !m.headLarge && k == 6 && !uncertain && (m.regions.maxOrNull() ?: 0.0) >= MOVE

        fun explain(k: Int, uncertain: Boolean, m: Result?): String {
            if (m == null || !m.ready) return "运动解释（实验）：等待连续画面…"
            if (m.headLarge) return "判断依据（参考）：头部移动较大，局部运动暂不解释"
            if (k < 0 || uncertain) return "判断依据（参考）：模型得分偏低，暂不解释"
            val moved = (0 until 4).filter { m.groups[it] >= MOVE }
            fun names(gs: List<Int>) = gs.joinToString("、") { GROUP_ZH[it] }
            if (k == 6) return if (moved.isNotEmpty()) "微动（实验）：${names(moved)} 有细微运动，模型仍判为平静" else "判断依据（参考）：平静，面部各区域无明显运动"
            if (moved.isEmpty()) return "判断依据（参考）：「${CLASS_ZH[k]}」来自静态外观，当前无明显局部运动"
            val matched = EXPECT[k].filter { it in moved }
            return if (matched.isNotEmpty()) "判断依据（参考）：「${CLASS_ZH[k]}」＋ ${names(matched)} 区域运动，符合常见的${PHRASE[k]}"
            else "判断依据（参考）：「${CLASS_ZH[k]}」；运动在 ${names(moved)}，与常见的${PHRASE[k]}不同，仅供参考"
        }

        /** Same deterministic synthetic sequences as motion_layer.synthetic_patch (tests only). */
        fun syntheticPatch(kind: String, f: Int): DoubleArray = DoubleArray(P * P) { idx ->
            var x = (idx % P).toDouble(); var y = (idx / P).toDouble()
            if (kind == "head") {
                val a = 0.012 * f; val s = 1 + 0.006 * f; val dx = x - 32; val dy = y - 32
                x = 32 + (cos(a) * dx + sin(a) * dy) / s - 0.7 * f; y = 32 + (-sin(a) * dx + cos(a) * dy) / s - 0.45 * f
            } else if (kind == "mouth" || kind == "brow" || kind == "subtle") {
                val cx = if (kind == "brow") 18.0 else 32.0; val cy = if (kind == "brow") 14.0 else 50.0
                val amp = if (kind == "subtle") 0.35 else 1.0
                val e = exp(-((x - cx) * (x - cx) + (y - cy) * (y - cy)) / (2 * 25.0))
                val nx = x - 0.55 * amp * f * e; val ny = y + (if (kind == "brow") -0.45 else 0.35) * amp * f * e
                x = nx; y = ny
            }
            128 + 40 * sin(0.37 * x + 0.11 * y) + 30 * sin(0.23 * y - 0.19 * x + 1.0) + 20 * sin(0.71 * x) * cos(0.53 * y) + 12 * cos(0.9 * y + 0.3 * x)
        }
    }

    private var prev: DoubleArray? = null
    private var prevT = 0.0
    private val entries = ArrayDeque<Pair<Double, DoubleArray>>()
    var lastCostMs = 0.0
        private set

    fun reset() { prev = null; entries.clear() }

    /** Feed one 64x64 grey patch (0..255) at time [t] seconds; null (face lost) resets. */
    fun update(gray: DoubleArray?, t: Double): Result {
        val t0 = System.nanoTime()
        if (gray == null) { reset(); return result() }
        val cur = prepare(gray)
        val p = prev
        if (p != null && t - prevT > 0 && t - prevT <= MAX_GAP_S) entries.addLast(t to pairMotion(p, cur))
        else if (p != null) entries.clear()
        prev = cur; prevT = t
        while (entries.isNotEmpty() && entries.first().first <= t - WINDOW_S - 1e-6) entries.removeFirst()
        lastCostMs = (System.nanoTime() - t0) / 1e6
        return result()
    }

    fun result(): Result {
        val sums = DoubleArray(13)
        for ((_, v) in entries) for (i in 0 until 13) sums[i] += v[i]
        val regions = DoubleArray(12) { min(1.0, sums[it] / SAT) }
        val groups = DoubleArray(4) { g -> GROUP_MEMBERS[g].maxOf { regions[it] } }
        return Result(entries.isNotEmpty(), regions, groups, sums[12], sums[12] > HEAD_MAX)
    }
}
