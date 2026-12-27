package io.github.benjaminyy.fer

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.view.View
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceLandmark
import kotlin.math.min

/** Samples the eye-aligned 64x64 grey patch for [MotionExplainer] (one reused bitmap and buffers; worker thread only). */
class MotionPatch {
    private val patch = Bitmap.createBitmap(MotionExplainer.P, MotionExplainer.P, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(patch)
    private val pixels = IntArray(MotionExplainer.P * MotionExplainer.P)
    private val matrix = Matrix()
    private val values = FloatArray(9)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)

    fun eyes(face: Face): FloatArray {
        val l = face.getLandmark(FaceLandmark.LEFT_EYE)?.position
        val r = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position
        val b = face.boundingBox
        return if (l != null && r != null) floatArrayOf(l.x, l.y, r.x, r.y)
        else MotionExplainer.eyesFromBox(b.left.toFloat(), b.top.toFloat(), b.width().toFloat(), b.height().toFloat())
    }

    fun sample(src: Bitmap, eyes: FloatArray): DoubleArray? {
        val m = MotionExplainer.patchTransform(eyes[0].toDouble(), eyes[1].toDouble(), eyes[2].toDouble(), eyes[3].toDouble()) ?: return null
        values[0] = m[0].toFloat(); values[1] = m[1].toFloat(); values[2] = m[2].toFloat()
        values[3] = m[3].toFloat(); values[4] = m[4].toFloat(); values[5] = m[5].toFloat()
        values[6] = 0f; values[7] = 0f; values[8] = 1f
        matrix.setValues(values)
        canvas.drawColor(Color.GRAY)
        canvas.drawBitmap(src, matrix, paint)
        patch.getPixels(pixels, 0, MotionExplainer.P, 0, 0, MotionExplainer.P, MotionExplainer.P)
        return DoubleArray(pixels.size) { k ->
            val c = pixels[k]
            0.299 * ((c shr 16) and 255) + 0.587 * ((c shr 8) and 255) + 0.114 * (c and 255)
        }
    }

    fun close() { patch.recycle() }
}

/** 4.0: schematic face with the 12 motion regions shaded by their current score (Insights page). */
class MotionMapView(context: Context) : View(context) {
    var regions: DoubleArray? = null
        set(value) { field = value; invalidate() }
    private val night = (context.resources.configuration.uiMode and android.content.res.Configuration.UI_MODE_NIGHT_MASK) ==
        android.content.res.Configuration.UI_MODE_NIGHT_YES
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply { textAlign = Paint.Align.CENTER }
    override fun onDraw(c: Canvas) {
        super.onDraw(c)
        val caption = 22f * resources.displayMetrics.density
        val side = min(width.toFloat(), height - caption) - 8f
        val s = side / MotionExplainer.P
        val ox = (width - side) / 2f; val oy = (height - caption - side) / 2f
        val line = if (night) Color.rgb(45, 48, 68) else Color.rgb(226, 229, 239)
        val ink = if (night) Color.rgb(236, 238, 251) else Color.rgb(38, 43, 69)
        val accent = if (night) Color.rgb(139, 143, 240) else Color.rgb(99, 102, 217)
        paint.style = Paint.Style.STROKE; paint.strokeWidth = 2f; paint.color = line
        c.drawOval(RectF(ox + 5 * s, oy + 2 * s, ox + 59 * s, oy + 64 * s), paint)
        paint.style = Paint.Style.FILL
        val r = regions
        for ((i, reg) in MotionExplainer.REGIONS.withIndex()) {   // one dot per region: size and colour follow its score
            val v = (r?.getOrNull(i) ?: 0.0).toFloat().coerceIn(0f, 1f)
            paint.color = Color.argb((46 + 209 * v).toInt(), Color.red(accent), Color.green(accent), Color.blue(accent))
            c.drawCircle(ox + ((reg[2] as Int) + (reg[4] as Int)) / 2f * s, oy + ((reg[3] as Int) + (reg[5] as Int)) / 2f * s, s * (2.2f + 2.6f * v), paint)
        }
        text.textSize = 13f * resources.displayMetrics.scaledDensity; text.color = ink; text.isFakeBoldText = true
        val label = if (r == null) "等待连续画面…" else {
            val top = (0 until 12).sortedByDescending { r[it] }.filter { r[it] >= .05 }.take(3)
            if (top.isEmpty()) "各区域无明显运动"
            else "运动最多：" + top.joinToString(" · ") { MotionExplainer.REGION_ZH[it] + " " + (r[it] * 100).toInt() + "%" }
        }
        c.drawText(label, width / 2f, height - caption * .3f, text)
    }
}
