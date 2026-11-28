package io.github.benjaminyy.fer

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import kotlin.math.max

/** Lightweight overlay over the hardware camera preview. */
class FaceOverlay @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null): View(context, attrs) {
    private var box: RectF? = null
    private var sourceWidth = 1
    private var sourceHeight = 1
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style=Paint.Style.STROKE; color=Color.WHITE }
    private val display = RectF()
    fun update(face: RectF?, w: Int, h: Int, color: Int) {
        box=face;sourceWidth=w.coerceAtLeast(1);sourceHeight=h.coerceAtLeast(1);paint.color=color
        postInvalidateOnAnimation()
    }
    override fun onDraw(canvas: Canvas) {
        val face=box ?: return
        val scale=max(width.toFloat()/sourceWidth,height.toFloat()/sourceHeight)
        val dx=(width-sourceWidth*scale)/2f;val dy=(height-sourceHeight*scale)/2f
        display.set(face.left*scale+dx,face.top*scale+dy,face.right*scale+dx,face.bottom*scale+dy)
        paint.strokeWidth=2f*resources.displayMetrics.density
        canvas.drawRoundRect(display,18f,18f,paint)
    }
}
