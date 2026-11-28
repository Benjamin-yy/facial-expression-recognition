package io.github.benjaminyy.fer

import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * v2.2 label stabiliser, identical rules on Windows (emotion_session.py) and web (docs/app.js):
 * EMA on probabilities -> majority vote over the last frames -> hysteresis (a new label must win
 * `hold` frames in a row) -> confidence gate (top < minConf: 平静 if neutral is strong enough, else 识别中…).
 */
class Stabilizer(
    var alpha: Float = 0.3f,
    val window: Int = 5,
    var hold: Int = 3,
    val minConf: Float = 0.45f,
    val weakNeutral: Float = 0.25f,
    val neutral: Int = EmotionArt.NEUTRAL,
) {
    enum class State { NONE, UNCERTAIN, WEAK, STABLE, CHANGING }
    data class Result(val index: Int, val state: State, val probs: FloatArray?)

    private var ema: FloatArray? = null
    private val history = ArrayDeque<Int>()
    private var shown = -1
    private var pending = -1
    private var pendingCount = 0
    var switches = 0
        private set

    fun reset() { ema = null; history.clear(); shown = -1; pending = -1; pendingCount = 0; switches = 0 }

    fun update(p: FloatArray?): Result {
        if (p == null) {
            ema = null; history.clear(); shown = -1; pending = -1; pendingCount = 0
            return Result(-1, State.NONE, null)
        }
        val total = p.sum().takeIf { it > 0f } ?: 1f
        val q = FloatArray(p.size) { p[it] / total }
        val e = ema
        val s = if (e == null || e.size != q.size) q else FloatArray(q.size) { alpha * q[it] + (1 - alpha) * e[it] }
        ema = s
        val top = s.indices.maxByOrNull { s[it] }!!
        history.addLast(top)
        while (history.size > window) history.removeFirst()
        val counts = history.groupingBy { it }.eachCount()
        val best = counts.values.max()
        val tied = counts.filterValues { it == best }.keys
        val vote = if (top in tied) top else history.last { it in tied }
        var state = State.STABLE
        if (shown < 0) shown = vote
        else if (vote != shown) {
            if (vote == pending) pendingCount++ else { pending = vote; pendingCount = 1 }
            if (pendingCount >= hold) { shown = vote; switches++; pending = -1; pendingCount = 0 } else state = State.CHANGING
        } else { pending = -1; pendingCount = 0 }
        return gate(shown, state, s.copyOf())
    }

    /** Photo mode: same gate, no temporal smoothing. */
    fun single(p: FloatArray): Result {
        val total = p.sum().takeIf { it > 0f } ?: 1f
        val q = FloatArray(p.size) { p[it] / total }
        return gate(q.indices.maxByOrNull { q[it] }!!, State.STABLE, q)
    }

    private fun gate(index: Int, state: State, s: FloatArray): Result {
        if (s[index] < minConf) {
            if (index != neutral && neutral in s.indices && s[neutral] >= weakNeutral) return Result(neutral, State.WEAK, s)
            return Result(index, State.UNCERTAIN, s)
        }
        return Result(index, state, s)
    }

    companion object {
        /** strength 1 = config defaults; <1 more responsive, >1 steadier. */
        fun fromConfig(cfg: ModelConfig, strength: Float): Stabilizer = Stabilizer(
            alpha = min(1f, max(0.05f, cfg.emaAlpha / strength)), window = cfg.voteWindow,
            hold = max(1, (cfg.hysteresis * strength).roundToInt()), minConf = cfg.minConfidence, weakNeutral = cfg.weakNeutral,
            neutral = cfg.classes.indexOf("neutral"),
        )

        fun headline(r: Result): String = when {
            r.index < 0 || r.probs == null -> "未检测到人脸"
            r.state == State.UNCERTAIN -> "识别中…"
            else -> EmotionArt.friendly(r.index, r.probs[r.index])
        }
    }
}
