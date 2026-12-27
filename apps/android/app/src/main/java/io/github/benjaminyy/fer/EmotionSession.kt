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

/** Equal-interval observations of model output (0.5 s). A missing face breaks a transition.  */
class SessionLog(val mode: String, val model: String, private val clock: Long) {
    /** [m]: 4.0 motion layer, 12 region scores (0..1) + head motion; [mi]: 微动 flag. Both optional. */
    data class Sample(val t: Float, val p: FloatArray?, val k: Int, val m: FloatArray? = null, val mi: Boolean = false)
    data class MotionSummary(val n: Int, val micro: Int, val groups: FloatArray, val regions: FloatArray)
    data class Summary(val n: Int, val duration: Float, val means: FloatArray, val shares: FloatArray,
                       val confidence: Float, val switches: Int, val stability: Float?,
                       val labelSwitches: Int, val flipsPerMin: Float?)
    var started: String = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.ROOT).format(Date())
        private set
    val samples = mutableListOf<Sample>()
    data class Marker(val t: Float, val label: String)
    val markers = mutableListOf<Marker>()
    var title = "日常观察"
    fun mark(label: String = "关键时刻"): Boolean {
        val last = samples.lastOrNull() ?: return false
        markers += Marker(last.t,label); return true
    }
    /** 4.0: motion columns are added only when the motion layer recorded something in this session. */
    fun csv(): String {
        val motion = samples.any { it.m != null }
        val head = "\uFEFFseconds,label," + EmotionArt.CLASSES.joinToString(",") +
            (if (motion) "," + MotionExplainer.KEYS.joinToString(",") { "motion_$it" } + ",head_motion,micro" else "")
        return head + "\r\n" + samples.joinToString("\r\n") { s -> s.t.toString() + "," + (if(s.p==null)"" else EmotionArt.CLASSES[s.k]) + "," +
            (s.p?.joinToString(",") ?: List(EmotionArt.N){""}.joinToString(",")) +
            (if (!motion) "" else "," + (s.m?.joinToString(",") { String.format(Locale.ROOT, "%.4f", it) } ?: List(13){""}.joinToString(",")) + "," + (if (s.m == null) "" else if (s.mi) "1" else "0")) }
    }
    fun motionSummary(): MotionSummary {
        val withMotion = samples.filter { it.m != null && it.p != null }
        val regions = FloatArray(12) { r -> if (withMotion.isEmpty()) 0f else withMotion.sumOf { it.m!![r].toDouble() }.toFloat() / withMotion.size }
        val groups = FloatArray(4) { g -> if (withMotion.isEmpty()) 0f else withMotion.sumOf { s -> MotionExplainer.GROUP_MEMBERS[g].maxOf { s.m!![it] }.toDouble() }.toFloat() / withMotion.size }
        return MotionSummary(withMotion.size, withMotion.count { it.mi }, groups, regions)
    }
    fun motionNarrative(): String {
        val m = motionSummary()
        if (m.n == 0) return ""
        val g = (0 until 4).maxByOrNull { m.groups[it] }!!
        return "运动解释层（实验）：${m.n} 个采样带有局部运动数据，其中 ${m.micro} 个为「微动」（模型判为平静时出现局部细微运动）；平均运动最明显的部位是「${MotionExplainer.GROUP_ZH[g]}」。这只是去除头部移动后的局部运动统计，不是微表情识别。"
    }

    private val n = EmotionArt.N
    private val sums = FloatArray(n)
    private val counts = FloatArray(n)
    private var validCount = 0
    private var confidenceSum = 0f
    private var switches = 0
    private var labelSwitches = 0
    private var lastLabel = -1
    private var deltaSum = 0f
    private var pairCount = 0
    private var previous: FloatArray? = null
    private var cached: Summary? = null

    /** [label] is the stabilised label shown to the user; defaults to the arg-max. */
    fun add(p: FloatArray?, now: Long, force: Boolean = false, label: Int = -1, motion: DoubleArray? = null, micro: Boolean = false): Boolean {
        val t = (now - clock).coerceAtLeast(0) / 1000f
        if (!force && samples.isNotEmpty() && t - samples.last().t < .5f) return false
        require(p == null || (p.size == n && p.all { it.isFinite() && it >= 0 } && p.sum() > 0))
        val value = p?.let { a -> val sum = a.sum(); FloatArray(n) { a[it] / sum } }
        val top = value?.let { v -> v.indices.maxByOrNull { v[it] }!! } ?: -1
        val k = if (value == null) -1 else if (label in 0 until n) label else top
        val m = if (value != null && motion != null && motion.size == 13 && motion.all { it.isFinite() }) FloatArray(13) { motion[it].toFloat() } else null
        samples += Sample(t, value, k, m, m != null && micro)
        cached = null
        if (value == null) { previous = null; lastLabel = -1; return true }
        validCount++
        for (i in 0 until n) sums[i] += value[i]
        counts[k]++; confidenceSum += value[top]
        if (lastLabel >= 0 && k != lastLabel) labelSwitches++
        lastLabel = k
        previous?.let { q ->
            if (q.indices.maxByOrNull { q[it] } != top) switches++
            for (i in 0 until n) deltaSum += abs(value[i] - q[i]) / 2f
            pairCount++
        }
        previous = value
        return true
    }
    fun summary(): Summary {
        cached?.let { return it }
        val c = validCount.toFloat().coerceAtLeast(1f)
        val minutes = validCount * 0.5f / 60f
        return Summary(validCount, samples.lastOrNull()?.t ?: 0f,
            FloatArray(n) { sums[it] / c }, FloatArray(n) { counts[it] / c },
            confidenceSum / c, switches, if (pairCount > 0) 1f - deltaSum / pairCount else null,
            labelSwitches, if (minutes >= .25f) labelSwitches / minutes else null
        ).also { cached = it }
    }
    fun snapshot(): SessionLog {
        val copy = SessionLog(mode, model, clock)
        copy.started = started
        copy.title = title; copy.markers.addAll(markers)
        for (s in samples) copy.add(s.p, clock + (s.t * 1000).roundToLong(), true, s.k, s.m?.let { m -> DoubleArray(m.size) { m[it].toDouble() } }, s.mi)
        return copy
    }
    fun narrative(): String {
        val s = summary()
        if (s.n == 0) return "本次没有检测到人脸，暂无可总结的记录。"
        val order = (0 until n).sortedByDescending { s.means[it] }
        val a = order[0]; val b = order[1]
        val sb = StringBuilder()
        sb.append("本次共记录 ").append(s.duration.roundToInt()).append(" 秒、").append(s.n).append(" 个有效采样。")
        sb.append("模型输出以「").append(EmotionArt.ZH[a]).append("」为主（平均 ").append(pct0(s.means[a])).append("），其次是「")
            .append(EmotionArt.ZH[b]).append("」（").append(pct0(s.means[b])).append("）。")
        s.stability?.let { v ->
            sb.append("相邻采样的预测稳定度 ").append(pct0(v)).append("，表情").append(if (v >= .9f) "非常平稳" else if (v >= .75f) "较平稳" else "变化较多").append("。")
        }
        s.flipsPerMin?.let { sb.append("显示标签每分钟切换约 ").append(String.format(Locale.ROOT, "%.1f", it)).append(" 次。") }
        sb.append(motionNarrative())
        sb.append("以上只是表情识别模型的统计，不代表真实情绪、心理状态或性格。")
        return sb.toString()
    }
    private fun pct0(v: Float) = (v * 100).roundToInt().toString() + "%"
    fun json(): String {
        val s = summary()
        fun arr(p: FloatArray) = JSONArray(p.map { it.toDouble() })
        return JSONObject().put("version", "4.0").put("title", title).put("markers", JSONArray(markers.map { JSONObject().put("t",it.t).put("label",it.label) })).put("started", started).put("mode", mode).put("model", model)
            .put("classes", JSONArray(EmotionArt.CLASSES)).put("samples", s.n).put("duration", s.duration)
            .put("mean_probabilities", arr(s.means)).put("label_shares", arr(s.shares))
            .put("mean_confidence", s.confidence).put("switches", s.switches).put("label_switches", s.labelSwitches)
            .put("flips_per_min", s.flipsPerMin ?: JSONObject.NULL)
            .put("stability", s.stability ?: JSONObject.NULL).put("narrative", narrative())
            .put("motion_summary", motionSummary().let { m -> JSONObject().put("samples", m.n).put("micro", m.micro).put("groups", arr(m.groups)).put("regions", arr(m.regions))
                .put("region_keys", JSONArray(MotionExplainer.KEYS)).put("note", "实验性局部运动统计（M2E 启发的规则解释，非训练分类器）") })
            .put("timeline", JSONArray(samples.map { a -> JSONObject().put("t", a.t).put("k", a.k).put("p", a.p?.let { arr(it) } ?: JSONObject.NULL).also { o ->
                a.m?.let { m -> o.put("m", JSONArray((0 until 12).map { Math.round(m[it] * 1000) / 1000.0 })).put("h", Math.round(m[12] * 100) / 100.0).put("mi", if (a.mi) 1 else 0) } } }))
            .toString(2)
    }
    fun html(): String {
        val s = summary()
        fun esc(v: String) = v.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\"", "&quot;")
        fun pct(v: Float) = String.format(Locale.ROOT, "%.1f%%", v * 100)
        val bars = (0 until n).joinToString("") { i ->
            "<div class='row'><span>${EmotionArt.ZH[i]}</span><div class='track'><i style='width:${s.means[i]*100}%;background:${EmotionArt.HEX[i]}'></i></div><b>${pct(s.means[i])}</b></div>"
        }
        fun pt(i: Int, r: Double): String { val a = i * 2 * Math.PI / n - Math.PI / 2; return "${190 + r * cos(a)},${170 + r * sin(a)}" }
        val grid = listOf(.25, .5, .75, 1.0).joinToString("") { lv -> "<polygon points='${(0 until n).joinToString(" ") { pt(it, 120 * lv) }}' fill='none' stroke='var(--line)'/>" }
        val points = (0 until n).joinToString(" ") { i -> pt(i, 120.0 * max(.012f, s.means[i])) }
        val axes = (0 until n).joinToString("") { i ->
            val a = i * 2 * Math.PI / n - Math.PI / 2
            "<line x1='190' y1='170' x2='${190+120*cos(a)}' y2='${170+120*sin(a)}' stroke='var(--line)'/><text x='${190+142*cos(a)}' y='${175+142*sin(a)}' text-anchor='middle'>${EmotionArt.ZH[i]}</text>"
        }
        val timeline = samples.mapIndexed { i, a ->
            val next = samples.getOrNull(i+1)?.t ?: (a.t+.5f)
            val color = if (a.p != null && a.k >= 0) EmotionArt.HEX[a.k] else "#c9cedb"
            "<rect x='${a.t/max(s.duration,1f)*960}' y='0' width='${max(.2f,min(.75f,next-a.t)/max(s.duration,1f)*960)}' height='40' fill='$color'/>"
        }.joinToString("")
        val legend = (0 until n).joinToString("") { "<i style='background:${EmotionArt.HEX[it]}'></i>${EmotionArt.ZH[it]}" }
        return """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EmoNexus 情绪画像</title>
            <style>:root{--bg:#f4f5fb;--card:#fff;--ink:#262b45;--muted:#7f86a0;--line:#e3e5f0;--accent:#6366d9}@media(prefers-color-scheme:dark){:root{--bg:#12131c;--card:#1c1e2b;--ink:#eceefb;--muted:#9aa0bd;--line:#2d3044;--accent:#8b8ff0}}
            body{background:var(--bg);color:var(--ink);font:16px -apple-system,system-ui,sans-serif;margin:0}main{max-width:900px;margin:auto;padding:24px}section{background:var(--card);border-radius:24px;padding:22px;margin:16px 0}p,small{color:var(--muted)}.row{display:flex;gap:12px;margin:12px 0;align-items:center}.row span{width:42px}.row b{width:62px;text-align:right}.track{flex:1;background:var(--line);height:10px;border-radius:8px;overflow:hidden}.track i{display:block;height:100%;border-radius:8px}svg{max-width:100%}text{font:14px sans-serif;fill:var(--muted)}h1{font-size:30px}.m{display:inline-block;min-width:140px;margin:6px 10px 6px 0}.m b{display:block;font-size:24px;color:var(--accent)}.legend i{display:inline-block;width:10px;height:10px;border-radius:5px;margin:0 4px 0 10px}@media print{section{break-inside:avoid}}</style>
            <main><small>灵犀 EmoNexus · 情绪画像</small><h1>本次情绪画像</h1><p>${esc(started)} · ${esc(model)} · ${esc(mode)}</p>
            <section><span class='m'>有效采样<b>${s.n}</b></span><span class='m'>观察时长<b>${"%.1f".format(Locale.ROOT,s.duration)} 秒</b></span><span class='m'>平均得分<b>${pct(s.confidence)}</b></span><span class='m'>预测稳定度<b>${s.stability?.let { pct(it) } ?: "样本不足"}</b></span><span class='m'>标签切换<b>${s.flipsPerMin?.let { String.format(Locale.ROOT,"%.1f 次/分",it) } ?: "样本不足"}</b></span></section>
            <section><h2>小结</h2><p style='color:var(--ink);line-height:1.8'>${esc(narrative())}</p></section>
            <section><h2>七维表情画像</h2><svg width='380' height='350' viewBox='0 0 380 350'>$grid$axes<polygon points='$points' fill='#7d80e055' stroke='var(--accent)' stroke-width='2.5'/></svg>$bars<p>雷达与条形图为各类别平均预测概率。</p></section>
            <section><h2>情绪时间轴</h2><svg width='100%' viewBox='0 0 960 45'>$timeline</svg><p>0 秒 → ${"%.1f".format(Locale.ROOT,s.duration)} 秒 · 每 0.5 秒采样 · 灰色为未检测到人脸</p><p class='legend'>$legend</p></section>
            </main></html>""".trimIndent()
    }
}

object EmotionArt {
    val CLASSES = listOf("anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral")
    val ZH = listOf("生气", "厌恶", "恐惧", "开心", "悲伤", "惊讶", "平静")
    val EMOJI = listOf("😠", "🤢", "😨", "😊", "😢", "😮", "😐")
    val HEX = listOf("#E5737A", "#72AD86", "#9D86C6", "#EEB44F", "#6F97CC", "#EF9A6B", "#9AA3B5")
    val COLORS = HEX.map { Color.parseColor(it) }
    val N = CLASSES.size
    val NEUTRAL = CLASSES.indexOf("neutral")
    private val ink = Color.rgb(38,43,69)
    private val muted = Color.rgb(127,134,160)
    private val accent = Color.rgb(99,102,217)

    fun friendly(index: Int, confidence: Float): String = ZH.getOrElse(index) { "—" }

    fun text(c: Canvas, value: String, x: Float, y: Float, size: Float = 24f, color: Int = ink, bold: Boolean = false) {
        c.drawText(value,x,y,Paint(Paint.ANTI_ALIAS_FLAG).apply { this.color=color; textSize=size; typeface=Typeface.create("sans-serif",if(bold)Typeface.BOLD else Typeface.NORMAL) })
    }
    fun radar(c: Canvas, rect: RectF, means: FloatArray, labelColor: Int = muted, lineColor: Int = Color.rgb(226,229,239)) {
        val cx=rect.centerX(); val cy=rect.centerY(); val r=min(rect.width(),rect.height())*.36f
        fun point(i: Int, radius: Float): PointF { val a=i*2*Math.PI/N-Math.PI/2; return PointF(cx+radius*cos(a).toFloat(),cy+radius*sin(a).toFloat()) }
        val paint=Paint(Paint.ANTI_ALIAS_FLAG).apply { color=lineColor; style=Paint.Style.STROKE;strokeWidth=1.5f }
        for (level in listOf(.25f,.5f,.75f,1f)) {
            val path=Path(); for(i in 0 until N) { val p=point(i,r*level); if(i==0)path.moveTo(p.x,p.y) else path.lineTo(p.x,p.y) };path.close();c.drawPath(path,paint)
        }
        val ts=max(14f,min(rect.width(),rect.height())*.055f)
        val tp=Paint(Paint.ANTI_ALIAS_FLAG).apply { color=labelColor; textSize=ts; textAlign=Paint.Align.CENTER }
        for (i in 0 until N) {
            val p=point(i,r);c.drawLine(cx,cy,p.x,p.y,paint)
            val q=point(i,r+ts*1.25f);c.drawText(ZH[i],q.x,q.y+ts*.35f,tp)
        }
        val path=Path();for(i in 0 until N){val p=point(i,r*max(.015f,means.getOrElse(i){0f}));if(i==0)path.moveTo(p.x,p.y)else path.lineTo(p.x,p.y)};path.close()
        paint.style=Paint.Style.FILL;paint.color=Color.argb(90,99,102,217);c.drawPath(path,paint)
        paint.style=Paint.Style.STROKE;paint.color=accent;paint.strokeWidth=2.5f;c.drawPath(path,paint)
    }
    /** Colour strip of shown labels + probability curve of the label shown last. */
    fun timeline(c: Canvas, rect: RectF, log: SessionLog?, recent: Boolean = false, labelColor: Int = muted, track: Int = Color.rgb(236,238,246)) {
        val samples=log?.samples ?: emptyList();val end=samples.lastOrNull()?.t ?: 0f
        val start=if(recent)max(0f,end-90f)else 0f;val span=max(10f,end-start)
        val paint=Paint(Paint.ANTI_ALIAS_FLAG)
        val strip=RectF(rect.left,rect.bottom-rect.height()*.28f,rect.right,rect.bottom)
        val chart=RectF(rect.left,rect.top,rect.right,strip.top-rect.height()*.08f)
        paint.color=track;c.drawRoundRect(strip,8f,8f,paint)
        paint.strokeWidth=1f;c.drawLine(chart.left,chart.bottom,chart.right,chart.bottom,paint);c.drawLine(chart.left,chart.centerY(),chart.right,chart.centerY(),paint)
        val visible = if (recent) samples.asReversed() else samples
        for(s in visible){if(s.t<start)break;val x=rect.left+(s.t-start)/span*rect.width()
            paint.color=if(s.p!=null&&s.k>=0)COLORS[s.k] else Color.rgb(205,209,222)
            c.drawRect(x,strip.top,min(rect.right,x+max(2f,.5f/span*rect.width())),strip.bottom,paint)}
        val microPaint=Paint(Paint.ANTI_ALIAS_FLAG).apply { color=accent }
        for(s in samples){ if(s.t<start||!s.mi)continue
            val x=rect.left+(s.t-start)/span*rect.width(); c.drawCircle(x,strip.top-max(4f,rect.height()*.04f),max(2.5f,rect.height()*.025f),microPaint) }
        val cur=samples.lastOrNull { it.p!=null }?.k ?: -1
        if(cur>=0){
            val line=Paint(Paint.ANTI_ALIAS_FLAG).apply { color=COLORS[cur];style=Paint.Style.STROKE;strokeWidth=3f;strokeJoin=Paint.Join.ROUND }
            val path=Path();var open=false
            for(s in samples){ if(s.t<start)continue
                val p=s.p; if(p==null){open=false;continue}
                val x=rect.left+(s.t-start)/span*rect.width(); val y=chart.bottom-p[cur]*chart.height()
                if(!open){path.moveTo(x,y);open=true} else path.lineTo(x,y) }
            c.drawPath(path,line)
        }
        val ts=max(16f,rect.height()*.13f)
        text(c,"${start.toInt()}s",rect.left,rect.bottom+ts*1.2f,ts,labelColor)
        val endText=String.format(Locale.ROOT,"%.1fs",end)
        val w=Paint().apply{textSize=ts}.measureText(endText)
        text(c,endText,rect.right-w,rect.bottom+ts*1.2f,ts,labelColor)
    }
    fun report(log: SessionLog, frame: Bitmap?): Bitmap {
        val out=Bitmap.createBitmap(1080,1720,Bitmap.Config.ARGB_8888);val c=Canvas(out);c.drawColor(Color.rgb(244,245,251))
        text(c,"灵犀 EmoNexus · 情绪画像",48f,78f,40f,ink,true);text(c,log.started+" · "+log.model,48f,120f,22f,muted)
        if(frame!=null){val scale=min(984f/frame.width,420f/frame.height);val w=frame.width*scale;val h=frame.height*scale
            c.drawBitmap(frame,null,RectF((1080-w)/2,150f,(1080+w)/2,150f+h),Paint(Paint.FILTER_BITMAP_FLAG))}
        val s=log.summary();text(c,"七维情绪画像",48f,628f,30f,ink,true)
        radar(c,RectF(20f,650f,560f,1110f),s.means)
        val paint=Paint(Paint.ANTI_ALIAS_FLAG)
        for(i in 0 until N){val y=690f+i*52f;text(c,ZH[i],580f,y,23f);text(c,String.format(Locale.ROOT,"%.1f%%",s.means[i]*100),930f,y,23f)
            paint.color=Color.rgb(227,229,240);c.drawRoundRect(RectF(580f,y+10,1030f,y+20),5f,5f,paint)
            paint.color=COLORS[i];c.drawRoundRect(RectF(580f,y+10,580f+max(10f,450*s.means[i]),y+20),5f,5f,paint)}
        text(c,"情绪时间轴",48f,1170f,30f,ink,true);timeline(c,RectF(48f,1195f,1032f,1300f),log)
        for(i in 0 until N)text(c,"● "+ZH[i],48f+i*123,1370f,21f,COLORS[i])
        val words=log.narrative();var line="";var y=1430f
        val tp=Paint(Paint.ANTI_ALIAS_FLAG).apply{textSize=25f}
        for(ch in words){ line+=ch; if(tp.measureText(line)>980f||ch=='。'){ text(c,line,48f,y,25f);y+=40f;line="" } }
        if(line.isNotEmpty())text(c,line,48f,y,25f)
        return out
    }
    /** Watermark for one-tap screenshots. */
    fun watermark(src: Bitmap): Bitmap {
        val out=if(src.isMutable)src else src.copy(Bitmap.Config.ARGB_8888,true)
        val c=Canvas(out);val size=max(22f,out.width/38f)
        val mark="灵犀 EmoNexus · "+SimpleDateFormat("yyyy-MM-dd HH:mm",Locale.ROOT).format(Date())
        val tp=Paint(Paint.ANTI_ALIAS_FLAG).apply{color=Color.WHITE;textSize=size;typeface=Typeface.create("sans-serif-medium",Typeface.NORMAL)}
        val w=tp.measureText(mark);val pad=size*.6f
        val r=RectF(out.width-w-pad*3,out.height-size*2.4f,out.width-pad,out.height-pad)
        c.drawRoundRect(r,size*.6f,size*.6f,Paint(Paint.ANTI_ALIAS_FLAG).apply{color=Color.argb(130,20,22,40)})
        c.drawText(mark,r.left+pad,r.bottom-size*.55f,tp)
        return out
    }
}

class EmotionChart(context: Context, private val radarMode: Boolean = false): View(context) {
    var log: SessionLog? = null
        set(value) { field=value; invalidate() }
    private val night = (context.resources.configuration.uiMode and android.content.res.Configuration.UI_MODE_NIGHT_MASK) == android.content.res.Configuration.UI_MODE_NIGHT_YES
    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val label = if (night) Color.rgb(154,160,189) else Color.rgb(127,134,160)
        val line = if (night) Color.rgb(45,48,68) else Color.rgb(226,229,239)
        if(radarMode) EmotionArt.radar(canvas,RectF(0f,0f,width.toFloat(),height.toFloat()),log?.summary()?.means ?: FloatArray(EmotionArt.N),label,line)
        else EmotionArt.timeline(canvas,RectF(0f,6f,width.toFloat(),height-30f),log,true,label,line)
        if (!radarMode && log?.samples.isNullOrEmpty()) {
            val p = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { color = label; textAlign = android.graphics.Paint.Align.CENTER
                textSize = 13f * resources.displayMetrics.scaledDensity }
            canvas.drawText("开始识别后，这里会显示最近 90 秒的变化", width / 2f, (height - 30f) * .42f, p)
        }
    }
}
