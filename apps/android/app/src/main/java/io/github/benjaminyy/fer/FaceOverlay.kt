package io.github.benjaminyy.fer

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import kotlin.math.max

/** Lightweight overlay over the hardware camera preview: only a thin face box and a tiny tag per face. */
class FaceOverlay @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null): View(context, attrs) {
    data class Face(val box: RectF, val tag: String, val color: Int)
    private var faces: List<Face> = emptyList()
    private var sourceWidth = 1
    private var sourceHeight = 1
    private val density = resources.displayMetrics.density
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style=Paint.Style.STROKE; strokeWidth = 1.6f * density }
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG)
    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 11f * density; isFakeBoldText = true }
    private val display = RectF()
    private val chip = RectF()
    /** Fit mode must match the view showing the frame: FILL (camera preview) or FIT (photo). */
    var fillCenter = true

    fun update(list: List<Face>, w: Int, h: Int) {
        faces = list; sourceWidth = w.coerceAtLeast(1); sourceHeight = h.coerceAtLeast(1)
        postInvalidateOnAnimation()
    }
    fun clear() { faces = emptyList(); postInvalidateOnAnimation() }

    override fun onDraw(canvas: Canvas) {
        if (faces.isEmpty()) return
        val sx = width.toFloat() / sourceWidth; val sy = height.toFloat() / sourceHeight
        val scale = if (fillCenter) max(sx, sy) else kotlin.math.min(sx, sy)
        val dx = (width - sourceWidth * scale) / 2f; val dy = (height - sourceHeight * scale) / 2f
        for (f in faces) {
            display.set(f.box.left*scale+dx, f.box.top*scale+dy, f.box.right*scale+dx, f.box.bottom*scale+dy)
            paint.color = f.color
            val r = display.width() * .14f
            canvas.drawRoundRect(display, r, r, paint)
            if (f.tag.isNotEmpty()) {
                val tw = text.measureText(f.tag); val h = text.textSize * 1.65f; val pad = 7f * density
                val top = if (display.top - h - 4 * density > 0) display.top - h - 4 * density else display.top + 4 * density
                chip.set(display.left, top, display.left + tw + pad * 2, top + h)
                fill.color = Color.argb(205, Color.red(f.color), Color.green(f.color), Color.blue(f.color))
                canvas.drawRoundRect(chip, h / 2, h / 2, fill)
                canvas.drawText(f.tag, chip.left + pad, chip.bottom - h * .3f, text)
            }
        }
    }
}
