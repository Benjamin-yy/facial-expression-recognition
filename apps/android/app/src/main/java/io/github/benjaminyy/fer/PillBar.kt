package io.github.benjaminyy.fer

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View

/** 胶囊形进度条（类似 Apple 健康 / 健身的配色条）。value 取 0..1。 */
class PillBar @JvmOverloads constructor(ctx: Context, attrs: AttributeSet? = null) : View(ctx, attrs) {
    private val track = Paint(Paint.ANTI_ALIAS_FLAG)
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG)
    private val rect = RectF()

    var value = 0f
        set(v) { field = v.coerceIn(0f, 1f); invalidate() }

    var color: Int = Color.GRAY
        set(c) {
            field = c
            fill.color = c
            track.color = Color.argb(46, Color.red(c), Color.green(c), Color.blue(c))
            invalidate()
        }

    override fun onDraw(canvas: Canvas) {
        val h = height.toFloat()
        val w = width.toFloat()
        val r = h / 2f
        rect.set(0f, 0f, w, h)
        canvas.drawRoundRect(rect, r, r, track)
        if (value > 0.002f) {
            val fw = (w * value).coerceAtLeast(h)   // 最短也是一个圆点，保持胶囊形
            rect.set(0f, 0f, fw, h)
            canvas.drawRoundRect(rect, r, r, fill)
        }
    }
}
