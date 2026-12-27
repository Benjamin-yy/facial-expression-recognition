package io.github.benjaminyy.fer

import android.graphics.Bitmap
import android.graphics.Canvas
import android.os.Looper
import android.view.View
import android.widget.LinearLayout
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import org.robolectric.annotation.LooperMode
import java.io.File

@RunWith(RobolectricTestRunner::class)
@Config(sdk=[28])
@LooperMode(LooperMode.Mode.PAUSED)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class ResponsiveLayoutTest {
    @Test fun controlsRemainAccessibleAcrossPhoneAndTabletSizes() {
        for ((w,h) in listOf(320 to 568,360 to 740,412 to 915,800 to 600)) {
            RuntimeEnvironment.setQualifiers("w"+w+"dp-h"+h+"dp-mdpi")
            val controller=Robolectric.buildActivity(MainActivity::class.java).setup()
            val activity=controller.get()
            val decor=activity.window.decorView
            fun layout() {
                decor.measure(View.MeasureSpec.makeMeasureSpec(w,View.MeasureSpec.EXACTLY),View.MeasureSpec.makeMeasureSpec(h,View.MeasureSpec.EXACTLY))
                decor.layout(0,0,w,h)
                shadowOf(Looper.getMainLooper()).idle()
            }
            layout();layout()
            val root=activity.findViewById<View>(R.id.root)
            val controls=activity.findViewById<View>(R.id.controls)
            assertTrue("Controls below screen at "+w+"x"+h,controls.bottom<=root.height)
            for(id in listOf(R.id.startBtn,R.id.switchBtn,R.id.pickBtn,R.id.screenshotBtn,R.id.reportBtn)) {
                val button=activity.findViewById<View>(id)
                assertTrue("Action is too narrow",button.width>=46)
                assertTrue("Action outside row",button.right<=controls.width)
            }
            assertEquals("灵犀EmoNexus",activity.getString(R.string.app_name))
            val preview=activity.findViewById<View>(R.id.previewCard)
            val result=activity.findViewById<View>(R.id.resultCard)
            val pos=IntArray(2);val rpos=IntArray(2);preview.getLocationInWindow(pos);result.getLocationInWindow(rpos)
            assertTrue("Result bar must not cover the camera at "+w+"x"+h, rpos[1]>=pos[1]+preview.height)
            if(w<700) assertTrue("Camera too small at "+w+"x"+h+": "+preview.height, preview.height>=minOf(h*0.42f, w*1.3f))
            // 4.0: the motion row sits inside the result card, below the camera, and is visible without scrolling on common phones
            val motion=activity.findViewById<View>(R.id.motionBasis);val scroll=activity.findViewById<View>(R.id.contentScroll)
            val mpos=IntArray(2);val spos=IntArray(2);motion.getLocationInWindow(mpos);scroll.getLocationInWindow(spos)
            assertEquals(View.VISIBLE,activity.findViewById<View>(R.id.motionRow).visibility)
            assertTrue("Motion row must not cover the camera", mpos[1]>=pos[1]+preview.height)
            if(w<700&&h>=700) assertTrue("Motion row below the fold at "+w+"x"+h, mpos[1]+motion.height<=spos[1]+scroll.height)
            assertEquals(if(w>=700)LinearLayout.HORIZONTAL else LinearLayout.VERTICAL,
                activity.findViewById<LinearLayout>(R.id.contentColumns).orientation)
            activity.findViewById<View>(R.id.navInsights).performClick();layout();layout()
            assertEquals(View.VISIBLE,activity.findViewById<View>(R.id.insightsColumn).visibility)
            if(w<700) {
                val insights=Bitmap.createBitmap(w,h,Bitmap.Config.ARGB_8888)
                decor.draw(Canvas(insights))
                val folder=File("build/reports/ui").apply { mkdirs() }
                File(folder,"android-"+w+"x"+h+"-insights.png").outputStream().use { insights.compress(Bitmap.CompressFormat.PNG,100,it) }
                insights.recycle()
            }
            activity.findViewById<View>(R.id.navLive).performClick();layout();layout()
            val bitmap=Bitmap.createBitmap(w,h,Bitmap.Config.ARGB_8888)
            decor.draw(Canvas(bitmap))
            val folder=File("build/reports/ui").apply { mkdirs() }
            File(folder,"android-"+w+"x"+h+".png").outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG,100,it) }
            bitmap.recycle();controller.pause().stop().destroy()
        }
    }
}
