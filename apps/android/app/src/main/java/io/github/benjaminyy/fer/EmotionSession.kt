package io.github.benjaminyy.fer

import android.content.Context
import android.graphics.*
import android.view.View
import org.json.JSONArray
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.*

/** Equal-interval observations of expressions. A missing face breaks a transition. */
class SessionLog(val mode: String, val model: String, private val clock: Long) {
    data class Sample(val t: Float, val p: FloatArray?)
    data class Summary(val n: Int, val duration: Float, val means: FloatArray, val shares: FloatArray,
                       val confidence: Float, val switches: Int, val stability: Float?)
    var started: String = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.ROOT).format(Date())
        private set
    val samples = mutableListOf<Sample>()
    private val sums = FloatArray(7)
    private val counts = FloatArray(7)
    private var validCount = 0
    private var confidenceSum = 0f
    private var switches = 0
    private var deltaSum = 0f
    private var pairCount = 0
    private var previous: FloatArray? = null
    private var cached: Summary? = null

    fun add(p: FloatArray?, now: Long, force: Boolean = false): Boolean {
        val t = (now - clock).coerceAtLeast(0) / 1000f
        if (!force && samples.isNotEmpty() && t - samples.last().t < .5f) return false
        require(p == null || (p.size == 7 && p.all { it.isFinite() && it >= 0 } && p.sum() > 0))
        val value = p?.let { a -> val sum = a.sum(); FloatArray(7) { a[it] / sum } }
        samples += Sample(t, value)
        cached = null
        if (value == null) { previous = null; return true }
        validCount++
        for (i in 0..6) sums[i] += value[i]
        val top = value.indices.maxByOrNull { value[it] }!!
        counts[top]++; confidenceSum += value[top]
        previous?.let { q ->
            if (q.indices.maxByOrNull { q[it] } != top) switches++
            for (i in 0..6) deltaSum += abs(value[i] - q[i]) / 2f
            pairCount++
        }
        previous = value
        return true
    }
    fun summary(): Summary {
        cached?.let { return it }
        val n = validCount.toFloat().coerceAtLeast(1f)
        return Summary(validCount, samples.lastOrNull()?.t ?: 0f,
            FloatArray(7) { sums[it] / n }, FloatArray(7) { counts[it] / n },
            confidenceSum / n, switches, if (pairCount > 0) 1f - deltaSum / pairCount else null
        ).also { cached = it }
    }
    fun snapshot(): SessionLog {
        val copy = SessionLog(mode, model, clock)
        copy.started = started
        for (s in samples) copy.add(s.p, clock + (s.t * 1000).roundToLong(), true)
        return copy
    }
    fun json(): String {
        val s = summary()
        fun arr(p: FloatArray) = JSONArray(p.map { it.toDouble() })
        return JSONObject().put("version", "2.1").put("started", started).put("mode", mode).put("model", model)
            .put("classes", JSONArray(EmotionArt.CLASSES)).put("samples", s.n).put("duration", s.duration)
            .put("mean_probabilities", arr(s.means)).put("dominant_sample_shares", arr(s.shares))
            .put("mean_confidence", s.confidence).put("switches", s.switches)
            .put("stability", s.stability ?: JSONObject.NULL)
            .put("timeline", JSONArray(samples.map { a -> JSONObject().put("t", a.t).put("p", a.p?.let { arr(it) } ?: JSONObject.NULL) }))
            .toString(2)
    }
    fun html(): String {
        val s = summary()
        fun esc(v: String) = v.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\"", "&quot;")
        fun pct(v: Float) = String.format(Locale.ROOT, "%.1f%%", v * 100)
        val bars = (0..6).joinToString("") { i ->
            "<div class='row'><span>${EmotionArt.ZH[i]}</span><div class='track'><i style='width:${s.means[i]*100}%;background:${EmotionArt.HEX[i]}'></i></div><b>${pct(s.means[i])}</b></div>"
        }
        val points = (0..6).joinToString(" ") { i ->
            val a = i * 2 * Math.PI / 7 - Math.PI / 2
            "${180+125*s.means[i]*cos(a)},${160+125*s.means[i]*sin(a)}"
        }
        val axes = (0..6).joinToString("") { i ->
            val a = i * 2 * Math.PI / 7 - Math.PI / 2
            "<line x1='180' y1='160' x2='${180+125*cos(a)}' y2='${160+125*sin(a)}' stroke='#dddfea'/><text x='${180+150*cos(a)}' y='${165+150*sin(a)}' text-anchor='middle'>${EmotionArt.ZH[i]}</text>"
        }
        val timeline = samples.mapIndexed { i, a ->
            val next = samples.getOrNull(i+1)?.t ?: (a.t+.5f)
            val color = a.p?.let { p -> EmotionArt.HEX[p.indices.maxByOrNull { p[it] }!!] } ?: "#dfe3eb"
            "<rect x='${a.t/max(s.duration,1f)*960}' y='0' width='${max(.2f,min(.75f,next-a.t)/max(s.duration,1f)*960)}' height='40' fill='$color'/>"
        }.joinToString("")
        return """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EmoNexus 情绪画像</title>
            <style>body{background:#f3f4fa;color:#293047;font:16px system-ui,sans-serif;margin:0}main{max-width:900px;margin:auto;padding:28px}section{background:white;border-radius:24px;padding:24px;margin:18px 0}p,small{color:#80879d}.row{display:flex;gap:14px;margin:18px 0;align-items:center}.row span{width:45px}.row b{width:65px}.track{flex:1;background:#eeeef6;height:12px;border-radius:8px;overflow:hidden}.track i{display:block;height:100%;border-radius:8px}svg{max-width:100%}text{font:14px sans-serif;fill:#80879d}h1{font-size:32px}@media print{section{break-inside:avoid}}</style>
            <main><small>EmoNexus · 情绪画像</small><h1>你的本次情绪画像</h1><p>${esc(started)} · ${esc(model)} · ${esc(mode)}</p>
            <section><b>有效采样 ${s.n} 次</b><p>观察时长 ${"%.1f".format(Locale.ROOT,s.duration)} 秒 · 平均分类置信度 ${pct(s.confidence)}</p><p>类别切换 ${s.switches} 次 · 相邻预测稳定度 ${s.stability?.let { pct(it) } ?: "样本不足"}</p></section>
            <section><h2>七维表情分布</h2><svg width='360' height='330' viewBox='0 0 360 330'>$axes<polygon points='$points' fill='#8381cc55' stroke='#7875c8' stroke-width='2'/></svg>$bars<p>雷达与条形图为各类别平均预测概率。</p></section>
            <section><h2>Emotion Timeline · 时间轴</h2><svg width='100%' viewBox='0 0 960 45'>$timeline</svg><p>0 秒 → ${"%.1f".format(Locale.ROOT,s.duration)} 秒 · 每 0.5 秒采样 · 灰色为未检测到人脸</p></section>
            </main></html>""".trimIndent()
    }
}

object EmotionArt {
    val CLASSES = listOf("anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral")
    val ZH = listOf("生气", "厌恶", "恐惧", "开心", "悲伤", "惊讶", "平静")
    val HEX = listOf("#dc7d82", "#87aa91", "#a28bbc", "#dfb968", "#7d9fc4", "#dd9d78", "#969eaf")
    val COLORS = HEX.map { Color.parseColor(it) }
    private val ink = Color.rgb(41,48,71)
    private val muted = Color.rgb(128,135,157)
    fun text(c: Canvas, value: String, x: Float, y: Float, size: Float = 24f, color: Int = ink) {
        c.drawText(value,x,y,Paint(Paint.ANTI_ALIAS_FLAG).apply { this.color=color; textSize=size; typeface=Typeface.create("sans-serif",Typeface.NORMAL) })
    }
    fun radar(c: Canvas, rect: RectF, means: FloatArray) {
        val cx=rect.centerX(); val cy=rect.centerY(); val r=min(rect.width(),rect.height())*.34f
        fun point(i: Int, radius: Float): PointF { val a=i*2*Math.PI/7-Math.PI/2; return PointF(cx+radius*cos(a).toFloat(),cy+radius*sin(a).toFloat()) }
        val paint=Paint(Paint.ANTI_ALIAS_FLAG).apply { color=Color.rgb(226,229,239); style=Paint.Style.STROKE;strokeWidth=1.5f }
        for (level in listOf(.25f,.5f,.75f,1f)) {
            val path=Path(); for(i in 0..6) { val p=point(i,r*level); if(i==0)path.moveTo(p.x,p.y) else path.lineTo(p.x,p.y) };path.close();c.drawPath(path,paint)
        }
        for (i in 0..6) {
            val p=point(i,r);c.drawLine(cx,cy,p.x,p.y,paint)
            val q=point(i,r*1.22f);text(c,ZH[i],q.x-18,q.y+7,max(16f,rect.width()*.042f),muted)
        }
        val path=Path();for(i in 0..6){val p=point(i,r*max(.015f,means[i]));if(i==0)path.moveTo(p.x,p.y)else path.lineTo(p.x,p.y)};path.close()
        paint.style=Paint.Style.FILL;paint.color=Color.argb(100,137,131,207);c.drawPath(path,paint)
        paint.style=Paint.Style.STROKE;paint.color=Color.rgb(119,115,200);paint.strokeWidth=2.5f;c.drawPath(path,paint)
    }
    fun timeline(c: Canvas, rect: RectF, log: SessionLog?, recent: Boolean = false) {
        val samples=log?.samples ?: emptyList();val end=samples.lastOrNull()?.t ?: 0f
        val start=if(recent)max(0f,end-90f)else 0f;val span=max(10f,end-start)
        val paint=Paint(Paint.ANTI_ALIAS_FLAG)
        paint.color=Color.rgb(239,240,246);c.drawRoundRect(rect,8f,8f,paint)
        val visible = if (recent) samples.asReversed() else samples
        for(s in visible){if(s.t<start)break;val x=rect.left+(s.t-start)/span*rect.width()
            paint.color=s.p?.let { p -> COLORS[p.indices.maxByOrNull{p[it]}!!] } ?: Color.rgb(220,223,232)
            c.drawRect(x,rect.top,min(rect.right,x+max(2f,.5f/span*rect.width())),rect.bottom,paint)}
        text(c,"${start.toInt()}s",rect.left,rect.bottom+25,18f,muted)
        text(c,String.format(Locale.ROOT,"%.1fs",end),rect.right-65,rect.bottom+25,18f,muted)
    }
    fun report(log: SessionLog, frame: Bitmap?): Bitmap {
        val out=Bitmap.createBitmap(1080,1600,Bitmap.Config.ARGB_8888);val c=Canvas(out);c.drawColor(Color.rgb(245,246,251))
        text(c,"灵犀EmoNexus",48f,75f,38f);text(c,log.started+" · "+log.model,48f,115f,22f,muted)
        if(frame!=null){val scale=min(984f/frame.width,410f/frame.height);val w=frame.width*scale;val h=frame.height*scale
            c.drawBitmap(frame,null,RectF((1080-w)/2,145f,(1080+w)/2,145f+h),Paint(Paint.FILTER_BITMAP_FLAG))}
        val s=log.summary();text(c,"七维情绪画像",48f,610f,30f)
        radar(c,RectF(30f,630f,540f,1060f),s.means)
        val paint=Paint(Paint.ANTI_ALIAS_FLAG)
        for(i in 0..6){val y=675f+i*53f;text(c,ZH[i],570f,y,23f);text(c,String.format(Locale.ROOT,"%.1f%%",s.means[i]*100),900f,y,23f)
            paint.color=Color.rgb(230,232,241);c.drawRoundRect(RectF(570f,y+10,1000f,y+21),6f,6f,paint)
            paint.color=COLORS[i];c.drawRoundRect(RectF(570f,y+10,570f+430*s.means[i],y+21),6f,6f,paint)}
        text(c,"Emotion Timeline · 实时情绪时间轴",48f,1120f,28f);timeline(c,RectF(48f,1150f,1032f,1210f),log)
        for(i in 0..6)text(c,ZH[i],48f+i*140,1280f,22f,COLORS[i])
        text(c,"有效采样 ${s.n} 次  ·  观察时长 ${"%.1f".format(Locale.ROOT,s.duration)} 秒",48f,1355f,27f)
        text(c,"平均分类置信度 ${"%.1f%%".format(Locale.ROOT,s.confidence*100)}  ·  类别切换 ${s.switches} 次",48f,1405f,27f)
        text(c,"相邻预测稳定度 ${s.stability?.let { "%.1f%%".format(Locale.ROOT,it*100) } ?: "样本不足"}",48f,1455f,27f)

        return out
    }
}

class EmotionChart(context: Context, private val radarMode: Boolean = false): View(context) {
    var log: SessionLog? = null
        set(value) { field=value; invalidate() }
    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if(radarMode) EmotionArt.radar(canvas,RectF(0f,0f,width.toFloat(),height.toFloat()),log?.summary()?.means ?: FloatArray(7))
        else EmotionArt.timeline(canvas,RectF(0f,8f,width.toFloat(),height-32f),log,true)
    }
}
