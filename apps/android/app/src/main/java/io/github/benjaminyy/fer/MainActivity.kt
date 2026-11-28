package io.github.benjaminyy.fer

import android.Manifest
import android.animation.ValueAnimator
import android.annotation.SuppressLint
import android.app.Dialog
import android.content.ContentValues
import android.content.Intent
import android.os.Build
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.view.PixelCopy
import android.graphics.Rect
import androidx.camera.core.Preview
import androidx.camera.view.PreviewView
import android.provider.MediaStore
import androidx.appcompat.app.AlertDialog
import androidx.core.content.FileProvider
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.view.animation.DecelerateInterpolator
import android.view.animation.OvershootInterpolator
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.core.splashscreen.SplashScreen.Companion.installSplashScreen
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.core.widget.TextViewCompat
import androidx.exifinterface.media.ExifInterface
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.roundToInt

class MainActivity : AppCompatActivity() {
    companion object {
        private const val TAG = "FER"
        private const val MIN_FRAME_MS = 110L     // 最多约 20 FPS（分析和界面刷新都不超过这个频率）
        private const val SMOOTH = 0.6f          // 概率指数平滑，与网页版一致

        /** 每类情绪的表情符号和颜色（Apple 系统色） */
        private val EMOJI = mapOf(
            "happiness" to "😊", "sadness" to "😢", "happy" to "😊", "sad" to "😢", "anger" to "😠", "angry" to "😠", "fear" to "😨",
            "surprise" to "😮", "disgust" to "🤢", "contempt" to "😏", "neutral" to "😐",
        )
        private val COLOR = mapOf(
            "happiness" to R.color.emo_happy, "sadness" to R.color.emo_sad, "happy" to R.color.emo_happy, "sad" to R.color.emo_sad, "anger" to R.color.emo_anger,
            "angry" to R.color.emo_anger, "fear" to R.color.emo_fear, "surprise" to R.color.emo_surprise,
            "disgust" to R.color.emo_disgust, "contempt" to R.color.emo_contempt, "neutral" to R.color.emo_neutral,
        )
    }

    private class Row(val label: TextView, val bar: PillBar, val pct: TextView) {
        var anim: ValueAnimator? = null
    }

    private lateinit var view: ImageView
    private lateinit var cameraPreview: PreviewView
    private lateinit var faceOverlay: FaceOverlay
    private lateinit var placeholder: View
    private lateinit var resultCard: View
    private lateinit var topEmoji: TextView
    private lateinit var topLabel: TextView
    private lateinit var topSub: TextView
    private lateinit var topConf: TextView
    private lateinit var status: TextView
    private lateinit var startBtn: TextView
    private lateinit var switchBtn: TextView
    private lateinit var pickBtn: TextView
    private val rows = mutableListOf<Row>()
    private lateinit var cfg: ModelConfig
    private lateinit var emoColors: IntArray    // 只读，后台线程画人脸框时也用
    private var lastTop = -1
    private var modelInfo = ""
    @Volatile private var selectedPreset = "balanced"
    @Volatile private var generation = 0
    private var sessionLog: SessionLog? = null
    private var reportFolder: File? = null
    private var latestFrame: Bitmap? = null
    private lateinit var timelineView: EmotionChart
    private lateinit var portraitView: EmotionChart
    private lateinit var portraitStats: TextView
    private var lastErrorAt = 0L
    private val reportWorker = Executors.newSingleThreadExecutor()
    private var reportReady = false
    private var pendingOpenReport = false
    @Volatile private var uiPending = false
    private var analysisIntervalMs = MIN_FRAME_MS

    // 所有模型推理都在这一个后台线程里做；分类器只在这个线程创建/使用/释放
    private val worker: ExecutorService = Executors.newSingleThreadExecutor()
    private var classifier: EmotionClassifier? = null
    private var smoothed: FloatArray? = null
    private var lastFrame = 0L
    private var fps = 0f

    private var detector: FaceDetector? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var lensFacing = CameraSelector.LENS_FACING_FRONT
    @Volatile private var cameraWanted = false
    @Volatile private var cameraActive = false

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }

    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) startCamera() else {
            cameraWanted = false
            setStartState(false)
            status.text = "相机权限未开启"
        }
    }
    private val pickImage = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) runOnPhoto(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        installSplashScreen()
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        setupEdgeToEdge()

        view = findViewById(R.id.view)
        cameraPreview = findViewById(R.id.cameraPreview)
        cameraPreview.implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        cameraPreview.scaleType = PreviewView.ScaleType.FILL_CENTER
        faceOverlay = findViewById(R.id.faceOverlay)
        placeholder = findViewById(R.id.placeholder)
        resultCard = findViewById(R.id.resultCard)
        topEmoji = findViewById(R.id.topEmoji)
        topLabel = findViewById(R.id.topLabel)
        topSub = findViewById(R.id.topSub)
        topConf = findViewById(R.id.topConf)
        status = findViewById(R.id.status)
        startBtn = findViewById(R.id.startBtn)
        switchBtn = findViewById(R.id.switchBtn)
        pickBtn = findViewById(R.id.pickBtn)

        findViewById<View>(R.id.previewCard).clipToOutline = true   // 取景画面裁成圆角
        selectedPreset = getPreferences(MODE_PRIVATE).getString("preset", "balanced") ?: "balanced"
        cfg = ModelConfig.load(this, selectedPreset)
        require(cfg.classes == EmotionArt.CLASSES)
        timelineView = EmotionChart(this)
        findViewById<LinearLayout>(R.id.timelineHolder).addView(timelineView, LinearLayout.LayoutParams(-1, (95 * resources.displayMetrics.density).toInt()))
        portraitView = EmotionChart(this, true)
        findViewById<LinearLayout>(R.id.portraitHolder).addView(portraitView, LinearLayout.LayoutParams(-1, (250 * resources.displayMetrics.density).toInt()))
        portraitStats = findViewById(R.id.portraitStats)
        emoColors = IntArray(cfg.classes.size) { ContextCompat.getColor(this, COLOR[cfg.classes[it]] ?: R.color.emo_neutral) }
        modelInfo = "模型 ${cfg.inputs.joinToString { "${it.first}(${it.second})" }} · ${cfg.classes.size} 类"
        buildBars()

        TextViewCompat.setCompoundDrawableTintList(startBtn, ColorStateList.valueOf(ContextCompat.getColor(this, R.color.on_accent)))
        val accent = ColorStateList.valueOf(ContextCompat.getColor(this, R.color.accent))
        TextViewCompat.setCompoundDrawableTintList(switchBtn, accent)
        TextViewCompat.setCompoundDrawableTintList(pickBtn, accent)

        tappable(startBtn) { if (cameraWanted) stopCamera() else requestCamera() }
        tappable(switchBtn) {
            lensFacing = if (lensFacing == CameraSelector.LENS_FACING_FRONT) CameraSelector.LENS_FACING_BACK else CameraSelector.LENS_FACING_FRONT
            if (cameraWanted) startCamera()
            else status.text = if (lensFacing == CameraSelector.LENS_FACING_FRONT) "已选前置摄像头" else "已选后置摄像头"
        }
        tappable(pickBtn) {
            stopCamera()
            pickImage.launch("image/*")
        }
        tappable(findViewById(R.id.aboutBtn)) { showAbout() }
        tappable(findViewById(R.id.modelBtn)) { chooseModel() }
        tappable(findViewById(R.id.screenshotBtn)) { saveScreenshot() }
        tappable(findViewById(R.id.reportBtn)) { openReport() }
        updateModelButton()
        status.text = ""
        val root = findViewById<View>(R.id.root)
        root.addOnLayoutChangeListener { _, l, t, r, b, ol, ot, or, ob ->
            if (r-l != or-ol || b-t != ob-ot) adjustLayout(r-l,b-t)
        }
        root.post { adjustLayout(root.width,root.height) }
    }

    // ---------------- 外观 ----------------
    private fun setupEdgeToEdge() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        val root = findViewById<View>(R.id.root)
        val night = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES
        WindowInsetsControllerCompat(window, root).apply {
            isAppearanceLightStatusBars = !night
            isAppearanceLightNavigationBars = !night
        }
        val baseStart = root.paddingStart
        val baseEnd = root.paddingEnd
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            v.setPaddingRelative(baseStart + bars.left, bars.top, baseEnd + bars.right, bars.bottom)
            insets
        }
    }

    /** 点按：轻微缩放 + 触感反馈 */
    @SuppressLint("ClickableViewAccessibility")
    private fun tappable(v: View, action: () -> Unit) {
        v.setOnTouchListener { b, e ->
            when (e.actionMasked) {
                MotionEvent.ACTION_DOWN -> b.animate().scaleX(0.95f).scaleY(0.95f).setDuration(90).start()
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL ->
                    b.animate().scaleX(1f).scaleY(1f).setDuration(160).setInterpolator(OvershootInterpolator(2f)).start()
            }
            false
        }
        v.setOnClickListener {
            it.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
            action()
        }
    }

    private fun setStartState(running: Boolean) {
        startBtn.text = if (running) "停止" else "开始"
        startBtn.setCompoundDrawablesRelativeWithIntrinsicBounds(
            null, ContextCompat.getDrawable(this, if (running) R.drawable.ic_stop else R.drawable.ic_play), null, null
        )
        val fg = if (running) Color.WHITE else ContextCompat.getColor(this, R.color.on_accent)
        startBtn.setTextColor(fg)
        TextViewCompat.setCompoundDrawableTintList(startBtn, ColorStateList.valueOf(fg))
        startBtn.setBackgroundResource(if (running) R.drawable.control_stop else R.drawable.control_primary)
    }

    private fun buildBars() {
        val box = findViewById<LinearLayout>(R.id.bars)
        val dp = resources.displayMetrics.density
        val secondary = ContextCompat.getColor(this, R.color.label_secondary)
        rows.forEach { it.anim?.cancel() }; rows.clear(); box.removeAllViews()
        cfg.classesZh.forEachIndexed { i, name ->
            val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
            val lab = TextView(this).apply {
                text = name
                setTextColor(secondary); textSize = 14f
                width = (46 * dp).toInt(); maxLines = 1
            }
            val bar = PillBar(this).apply { color = emoColors[i] }
            val pct = TextView(this).apply {
                text = "0%"; setTextColor(secondary); textSize = 13f; gravity = Gravity.END
                width = (44 * dp).toInt(); fontFeatureSettings = "tnum"
            }
            row.addView(lab)
            row.addView(bar, LinearLayout.LayoutParams(0, (8 * dp).toInt(), 1f).apply { marginStart = (8 * dp).toInt(); marginEnd = (8 * dp).toInt() })
            row.addView(pct)
            val rowHeight=max(30*dp,24*resources.displayMetrics.scaledDensity).toInt()
            box.addView(row, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,rowHeight))
            rows += Row(lab, bar, pct)
        }
    }

    private fun render(probs: FloatArray?) {
        val recorded = sessionLog?.add(probs, SystemClock.elapsedRealtime(), sessionLog?.mode == "photo") ?: false
        if (recorded) refreshPortrait()
        val secondary = ContextCompat.getColor(this, R.color.label_secondary)
        val labelColor = ContextCompat.getColor(this, R.color.label)
        if (probs == null) {
            topLabel.text = "未检测到人脸"
            topSub.text = ""
            lastTop = -1
            topConf.text = ""
            rows.forEach { r -> animateRow(r, 0f) }
            highlight(-1, secondary, labelColor)
            showResultCard(false)
            return
        }
        var top = 0
        for (i in probs.indices) if (probs[i] > probs[top]) top = i
        rows.forEachIndexed { i, r -> animateRow(r, probs.getOrElse(i) { 0f }) }
        if (top != lastTop) {
            highlight(top, secondary, labelColor)
            topEmoji.text = EMOJI[cfg.classes[top]] ?: "🙂"

            topLabel.text = cfg.classesZh[top]
            topConf.setTextColor(emoColors[top])
            lastTop = top
        }
        topSub.text = cfg.classes[top].replaceFirstChar { it.uppercase() }
        topConf.text = "${(probs[top] * 100).roundToInt()}%"
        showResultCard(true)
    }

    private fun highlight(top: Int, secondary: Int, labelColor: Int) {
        rows.forEachIndexed { i, r ->
            val on = i == top
            r.label.setTextColor(if (on) labelColor else secondary)
            r.label.setTypeface(null, if (on) Typeface.BOLD else Typeface.NORMAL)
            r.pct.setTextColor(if (on) emoColors[i] else secondary)
            r.pct.setTypeface(null, if (on) Typeface.BOLD else Typeface.NORMAL)
            val a = if (top < 0 || on) 1f else 0.55f
            if (r.bar.alpha != a) r.bar.animate().alpha(a).setDuration(200).start()
        }
    }

    private fun animateRow(r: Row, target: Float) {
        if (kotlin.math.abs(r.bar.value - target) >= .003f) r.bar.value = target
        val value = (target * 100).roundToInt().toString() + "%"
        if (r.pct.text.toString() != value) r.pct.text = value
    }

    private fun showResultCard(show: Boolean) {
        if (show && resultCard.visibility != View.VISIBLE) {
            resultCard.alpha = 0f
            resultCard.translationY = 24f * resources.displayMetrics.density
            resultCard.visibility = View.VISIBLE
            resultCard.animate().alpha(1f).translationY(0f).setDuration(280).setInterpolator(DecelerateInterpolator()).start()
        } else if (!show && resultCard.visibility == View.VISIBLE) {
            resultCard.animate().alpha(0f).setDuration(180).withEndAction { resultCard.visibility = View.INVISIBLE }.start()
        }
    }

    private fun resetResults() {
        lastTop = -1
        topLabel.text = "—"
        topSub.text = "等待检测人脸"
        topConf.text = ""
        rows.forEach { animateRow(it, 0f) }
        highlight(-1, ContextCompat.getColor(this, R.color.label_secondary), ContextCompat.getColor(this, R.color.label))
        showResultCard(false)
    }

    private fun showAbout() {
        val d = Dialog(this, R.style.AboutDialog)
        d.setContentView(R.layout.sheet_about)
        d.window?.apply {
            setLayout(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            setGravity(Gravity.BOTTOM)
        }
        val ver = try { packageManager.getPackageInfo(packageName, 0).versionName } catch (e: Exception) { null }
        d.findViewById<TextView>(R.id.aboutVersion)?.text = "EmoNexus"
        d.findViewById<TextView>(R.id.aboutModel)?.text = presetName() + "\n" + cfg.classesZh.joinToString(" · ")
        d.findViewById<View>(R.id.aboutDone)?.setOnClickListener {
            it.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
            d.dismiss()
        }
        d.setCanceledOnTouchOutside(true)
        d.show()
    }

    // ---------------- 模型（后台线程） ----------------
    private fun ensureModels(): EmotionClassifier {
        if (detector == null) {
            detector = FaceDetection.getClient(
                FaceDetectorOptions.Builder()
                    .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                    .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                    .setMinFaceSize(0.1f)
                    .build()
            )
        }
        classifier?.let { return it }
        runOnUiThread { status.text = "准备中…" }
        val c = EmotionClassifier(applicationContext, selectedPreset)
        classifier = c

        return c
    }

    private fun releaseModels() {
        worker.execute {
            classifier?.close()
            classifier = null
            smoothed = null

        }
    }

    private fun detect(bmp: Bitmap): List<Face> =
        Tasks.await(detector!!.process(InputImage.fromBitmap(bmp, 0)))

    /** 在画面上画一个细的圆角人脸框（颜色随当前情绪变化） */
    private fun annotate(src: Bitmap, face: Face?, top: Int): Bitmap {
        val out = if (src.isMutable) src else src.copy(Bitmap.Config.ARGB_8888, true)
        if (face == null) return out
        val c = Canvas(out)
        val r = RectF(face.boundingBox)
        val color = if (top >= 0) emoColors[top] else Color.WHITE
        val sw = max(2f, out.width / 220f)
        val radius = r.width() * 0.16f
        glowPaint.color = Color.argb(70, Color.red(color), Color.green(color), Color.blue(color))
        glowPaint.strokeWidth = sw * 3.5f
        c.drawRoundRect(r, radius, radius, glowPaint)
        boxPaint.color = Color.argb(235, Color.red(color), Color.green(color), Color.blue(color))
        boxPaint.strokeWidth = sw
        c.drawRoundRect(r, radius, radius, boxPaint)
        return out
    }

    // ---------------- 摄像头 ----------------
    private fun requestCamera() {
        beginSession("camera")
        cameraWanted = true
        setStartState(true)
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startCamera()
        else askCamera.launch(Manifest.permission.CAMERA)
    }

    private fun startCamera() {
        if (sessionLog == null || reportFolder != null) beginSession("camera")
        generation++
        cameraWanted = true
        setStartState(true)
        view.visibility = View.GONE
        cameraPreview.visibility = View.VISIBLE
        faceOverlay.visibility = View.VISIBLE
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                val provider = future.get()
                cameraProvider = provider
                provider.unbindAll()
                if (!cameraWanted) return@addListener
                var facing = lensFacing
                val sel = { f: Int -> CameraSelector.Builder().requireLensFacing(f).build() }
                if (!provider.hasCamera(sel(facing))) {
                    facing = if (facing == CameraSelector.LENS_FACING_FRONT) CameraSelector.LENS_FACING_BACK else CameraSelector.LENS_FACING_FRONT
                    lensFacing = facing
                }
                val analysis = ImageAnalysis.Builder()
                    .setResolutionSelector(
                        ResolutionSelector.Builder().setResolutionStrategy(
                            ResolutionStrategy(Size(480, 360), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)
                        ).build()
                    )
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                val front = facing == CameraSelector.LENS_FACING_FRONT
                worker.execute { smoothed = null }
                analysis.setAnalyzer(worker) { proxy -> analyze(proxy, front) }
                val preview = Preview.Builder().build().also { it.setSurfaceProvider(cameraPreview.surfaceProvider) }
                provider.bindToLifecycle(this, sel(facing), preview, analysis)
                cameraActive = true
                placeholder.visibility = View.GONE
                status.text = "识别中"
            } catch (e: Exception) {
                Log.e(TAG, "camera", e)
                cameraWanted = false
                cameraActive = false
                setStartState(false)
                status.text = "无法打开摄像头：${e.message}"
            }
        }, ContextCompat.getMainExecutor(this))
    }

    /** 停止摄像头：解绑相机并释放模型 */
    private fun stopCamera() {
        generation++
        finishSession()
        val wasOn = cameraWanted
        cameraWanted = false
        cameraActive = false
        cameraProvider?.unbindAll()
        setStartState(false)
        cameraPreview.visibility = View.GONE
        faceOverlay.visibility = View.GONE
        latestFrame?.let { view.setImageBitmap(it); view.visibility = View.VISIBLE }
        if (wasOn) {
            status.text = "已停止"
        }
    }

    private fun analyze(proxy: ImageProxy, front: Boolean) {
        try {
            if (!cameraActive) return
            val token = generation
            val now = SystemClock.elapsedRealtime()
            if (now - lastFrame < analysisIntervalMs || uiPending) return
            val workStarted = SystemClock.elapsedRealtime()
            val dt = (now - lastFrame).coerceAtLeast(1)
            lastFrame = now
            val cls = ensureModels()
            val raw = proxy.toBitmap()
            val m = Matrix()
            m.postRotate(proxy.imageInfo.rotationDegrees.toFloat())
            if (front) m.postScale(-1f, 1f)      // 前置镜像显示（模型内部已做翻转 TTA，不影响结果）
            val bmp = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true)
            if (bmp !== raw) raw.recycle()
            val faces = detect(bmp)
            val face = faces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }
            var top = -1
            if (face != null) {        // 只有检测到人脸才跑表情模型
                val p = cls.predict(bmp, RectF(face.boundingBox), face.allLandmarks)
                val s = smoothed
                smoothed = if (s == null || s.size != p.size) p else FloatArray(p.size) { SMOOTH * s[it] + (1 - SMOOTH) * p[it] }
                val sp = smoothed!!
                top = 0
                for (i in sp.indices) if (sp[i] > sp[top]) top = i
            } else {
                smoothed = null
            }
            val out = annotate(bmp, face, top)
            if (out !== bmp) bmp.recycle()
            val probs = smoothed?.copyOf()
            val faceBox = face?.let { RectF(it.boundingBox) }
            val color = if (top >= 0) emoColors[top] else Color.WHITE
            val workMs = SystemClock.elapsedRealtime() - workStarted
            analysisIntervalMs = (workMs * 11 / 10).coerceIn(MIN_FRAME_MS, 280L)
            uiPending = true
            runOnUiThread {
                try {
                    if (cameraActive && token == generation) {
                        val old = latestFrame
                        latestFrame = out
                        faceOverlay.update(faceBox, out.width, out.height, color)
                        render(probs)
                        old?.takeIf { it !== out && !it.isRecycled }?.recycle()
                    } else out.recycle()
                } finally { uiPending = false }
            }
        } catch (e: Exception) {
            Log.e(TAG, "analyze", e)
            val at = SystemClock.elapsedRealtime()
            if (at - lastErrorAt > 3000) {
                lastErrorAt = at
                runOnUiThread { if (cameraActive) status.text = "识别失败：" + e.message }
            }
        } finally {
            proxy.close()
        }
    }

    // ---------------- 照片 ----------------
    private fun runOnPhoto(uri: Uri) {
        beginSession("photo")
        val token = ++generation
        placeholder.visibility = View.GONE
        cameraPreview.visibility = View.GONE
        faceOverlay.visibility = View.GONE
        view.visibility = View.VISIBLE
        view.scaleType = ImageView.ScaleType.FIT_CENTER
        status.text = "正在识别…"
        worker.execute {
            try {
                val cls = ensureModels()
                val bmp = decodeImage(uri)
                val faces = detect(bmp)
                val face = faces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }
                var probs: FloatArray? = null
                var top = -1
                if (face != null) {
                    val p = cls.predict(bmp, RectF(face.boundingBox), face.allLandmarks)
                    probs = p
                    top = 0
                    for (i in p.indices) if (p[i] > p[top]) top = i
                }
                val out = annotate(bmp, face, top)
                runOnUiThread {
                    if (token != generation) return@runOnUiThread
                    latestFrame = out
                    view.setImageBitmap(out)
                    if (probs == null) { resetResults(); render(null) } else render(probs)
                    finishSession()
                    status.text = if (face == null) "未检测到人脸" else "识别完成"
                }
            } catch (e: Exception) {
                Log.e(TAG, "photo", e)
                runOnUiThread { status.text = "识别失败：${e.message}" }
            }
        }
    }

    private fun decodeImage(uri: Uri): Bitmap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri).use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        while (max(bounds.outWidth, bounds.outHeight) / (sample * 2) >= 1600) sample *= 2
        val opts = BitmapFactory.Options().apply { inSampleSize = sample; inPreferredConfig = Bitmap.Config.ARGB_8888 }
        val bmp = contentResolver.openInputStream(uri).use { BitmapFactory.decodeStream(it, null, opts) }
            ?: throw IllegalArgumentException("无法读取这张图片")
        val orient = try {
            contentResolver.openInputStream(uri).use { ExifInterface(it!!).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL) }
        } catch (e: Exception) { ExifInterface.ORIENTATION_NORMAL }
        val m = Matrix()
        when (orient) {
            ExifInterface.ORIENTATION_ROTATE_90 -> m.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> m.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> m.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> m.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> { m.postRotate(90f); m.postScale(-1f, 1f) }
            ExifInterface.ORIENTATION_TRANSVERSE -> { m.postRotate(270f); m.postScale(-1f, 1f) }
        }
        return if (m.isIdentity) bmp else Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
    }


    // ---------------- Sessions, exports and model selection ----------------
    private fun presetName() = if (selectedPreset == "fast") "极速 · MobileFaceNet" else "精度 · DDAMFN++"
    private fun updateModelButton() { findViewById<TextView>(R.id.modelBtn).text = if (selectedPreset == "fast") "极速 ▾" else "精度 ▾" }
    private fun chooseModel() {
        AlertDialog.Builder(this).setTitle("识别模式")
            .setSingleChoiceItems(arrayOf("精度 · DDAMFN++", "极速 · MobileFaceNet"), if (selectedPreset == "fast") 1 else 0) { dialog, which ->
                stopCamera()
                releaseModels()
                selectedPreset = if (which == 1) "fast" else "balanced"
                getPreferences(MODE_PRIVATE).edit().putString("preset", selectedPreset).apply()
                cfg = ModelConfig.load(this, selectedPreset)
                emoColors = IntArray(7) { EmotionArt.COLORS[it] }
                modelInfo = presetName() + " · 7 类"
                buildBars(); resetResults(); updateModelButton()
                status.text = "已切换"
                dialog.dismiss()
            }.setNegativeButton("取消", null).show()
    }
    private fun beginSession(mode: String) {
        generation++
        sessionLog = SessionLog(mode, presetName(), SystemClock.elapsedRealtime())
        reportFolder = null; reportReady = false; pendingOpenReport = false
        view.setImageDrawable(null)
        latestFrame?.takeIf { !it.isRecycled }?.recycle()
        latestFrame = null; lastTop = -1
        resetResults()
        refreshPortrait()
    }
    private fun refreshPortrait() {
        timelineView.log = sessionLog; portraitView.log = sessionLog
        val s = sessionLog?.summary()
        portraitStats.text = if (s == null || s.n == 0) "暂无记录"
            else "有效采样 " + s.n + " 次  ·  观察 " + "%.1f".format(Locale.ROOT,s.duration) + " 秒\n平均分类置信度 " +
                "%.1f%%".format(Locale.ROOT,s.confidence*100) + "  ·  类别切换 " + s.switches + " 次\n相邻预测稳定度 " +
                (s.stability?.let { "%.1f%%".format(Locale.ROOT,it*100) } ?: "样本不足")
    }
    private fun finishSession() {
        val original = sessionLog ?: return
        if (reportFolder != null || original.summary().n == 0) return
        val log = original.snapshot()
        val frame = latestFrame?.copy(Bitmap.Config.ARGB_8888, false)
        val name = SimpleDateFormat("yyyyMMdd-HHmmss-SSS",Locale.ROOT).format(Date())
        val dir = File(filesDir,"reports/" + name)
        reportFolder = dir; reportReady = false
        reportWorker.execute {
            try {
                dir.mkdirs()
                File(dir,"report.html").writeText(log.html(), Charsets.UTF_8)
                File(dir,"data.json").writeText(log.json(), Charsets.UTF_8)
                val png = EmotionArt.report(log, frame)
                File(dir,"portrait.png").outputStream().use { png.compress(Bitmap.CompressFormat.PNG,100,it) }
                png.recycle()
                runOnUiThread {
                    if (!isDestroyed && sessionLog === original) {
                        reportReady = true; status.text = "报告已保存"
                        if (pendingOpenReport) { pendingOpenReport=false; openReport() }
                    }
                }
            } catch (e: Exception) {
                runOnUiThread { if (!isDestroyed && sessionLog === original) { reportFolder=null; status.text="保存失败" } }
            } finally { frame?.recycle() }
        }
    }

    private fun openReport() {
        if (cameraWanted) stopCamera()
        finishSession()
        val dir = reportFolder
        if (dir == null) { status.text = "暂无记录";return }
        if (!reportReady) { pendingOpenReport=true;status.text="正在生成报告…";return }
        val image = ImageView(this).apply {
            setImageURI(Uri.fromFile(File(dir,"portrait.png")));adjustViewBounds=true
            scaleType=ImageView.ScaleType.FIT_CENTER
        }
        val scroll = android.widget.ScrollView(this).apply { addView(image) }
        AlertDialog.Builder(this).setTitle("情绪画像").setView(scroll)
            .setPositiveButton("分享报告") { _,_ -> shareReport(dir) }
            .setNeutralButton("保存画像") { _,_ -> savePortrait() }.setNegativeButton("关闭",null).show()
    }
    private fun shareReport(dir: File) {
        val uris = arrayListOf<Uri>()
        for (name in listOf("report.html","portrait.png","data.json"))
            uris += FileProvider.getUriForFile(this, packageName + ".files",File(dir,name))
        val intent = Intent(Intent.ACTION_SEND_MULTIPLE).apply {
            type="*/*";putParcelableArrayListExtra(Intent.EXTRA_STREAM,uris)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            clipData = android.content.ClipData.newUri(contentResolver,"EmoNexus report",uris[0]).also { clip ->
                for (uri in uris.drop(1)) clip.addItem(android.content.ClipData.Item(uri))
            }
        }
        startActivity(Intent.createChooser(intent,"导出本次分析报告"))
    }
    private fun savePortrait() {
        val log = sessionLog ?: return
        saveBitmap(EmotionArt.report(log, latestFrame))
    }
    private fun saveScreenshot() {
        if (latestFrame == null) { status.text="暂无画面";return }
        val root = findViewById<View>(R.id.root)
        val image = Bitmap.createBitmap(root.width, root.height, Bitmap.Config.ARGB_8888)
        if (Build.VERSION.SDK_INT >= 26) {
            val pos = IntArray(2); root.getLocationInWindow(pos)
            try {
                PixelCopy.request(window, Rect(pos[0],pos[1],pos[0]+root.width,pos[1]+root.height), image, { result ->
                    if (result == PixelCopy.SUCCESS) saveBitmap(image)
                    else { image.recycle(); savePortrait() }
                }, Handler(Looper.getMainLooper()))
            } catch (_: Exception) { image.recycle(); savePortrait() }
        } else {
            root.draw(Canvas(image))
            if (cameraActive) {
                val preview = cameraPreview.bitmap
                if (preview != null) {
                    val pos=IntArray(2);val rootPos=IntArray(2)
                    cameraPreview.getLocationInWindow(pos);root.getLocationInWindow(rootPos)
                    Canvas(image).drawBitmap(preview,(pos[0]-rootPos[0]).toFloat(),(pos[1]-rootPos[1]).toFloat(),null)
                    preview.recycle()
                }
            }
            saveBitmap(image)
        }
    }

    private fun saveBitmap(image: Bitmap) {
        reportWorker.execute {
        try {
            val name="EmoNexus-" + SimpleDateFormat("yyyyMMdd-HHmmss-SSS",Locale.ROOT).format(Date()) + ".png"
            if (Build.VERSION.SDK_INT >= 29) {
                val values=ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME,name);put(MediaStore.Images.Media.MIME_TYPE,"image/png")
                    put(MediaStore.Images.Media.RELATIVE_PATH,"Pictures/EmoNexus");put(MediaStore.Images.Media.IS_PENDING,1)
                }
                val uri=contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI,values) ?: error("无法创建图片")
                try {
                    contentResolver.openOutputStream(uri)?.use { check(image.compress(Bitmap.CompressFormat.PNG,100,it)) } ?: error("无法写入图片")
                    values.clear();values.put(MediaStore.Images.Media.IS_PENDING,0);contentResolver.update(uri,values,null,null)
                } catch(e:Exception) { contentResolver.delete(uri,null,null);throw e }
                runOnUiThread { if (!isDestroyed) status.text="已保存到相册" }
            } else {
                val folder=File(getExternalFilesDir(Environment.DIRECTORY_PICTURES),"EmoNexus").apply { mkdirs() }
                val file=File(folder,name);file.outputStream().use { image.compress(Bitmap.CompressFormat.PNG,100,it) }

                val uri=FileProvider.getUriForFile(this,packageName+".files",file)
                runOnUiThread { if (!isDestroyed) startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
                    type="image/png";putExtra(Intent.EXTRA_STREAM,uri);addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                },"保存图片")) }
            }
        } catch(e:Exception) { runOnUiThread { if (!isDestroyed) status.text="保存失败" } }
        finally { image.recycle() }
        }
    }

    private fun adjustLayout(width: Int, height: Int) {
        if (width <= 0 || height <= 0) return
        val density=resources.displayMetrics.density
        val wide=width/density >= 700
        val columns=findViewById<LinearLayout>(R.id.contentColumns)
        val capture=findViewById<LinearLayout>(R.id.captureColumn)
        val insights=findViewById<LinearLayout>(R.id.insightsColumn)
        columns.orientation=if(wide)LinearLayout.HORIZONTAL else LinearLayout.VERTICAL
        val gap=(12*density).toInt()
        capture.layoutParams=LinearLayout.LayoutParams(if(wide)0 else -1,-2,if(wide)1f else 0f).apply { marginEnd=if(wide)gap else 0 }
        insights.layoutParams=LinearLayout.LayoutParams(if(wide)0 else -1,-2,if(wide)1f else 0f)
        val available=if(wide)(width-44*density)/2f else width-32*density
        val previewHeight=(available*.84f).coerceIn(190*density,minOf(410*density,max(190*density,height*.46f)))
        findViewById<View>(R.id.previewCard).layoutParams.let { it.height=previewHeight.toInt();findViewById<View>(R.id.previewCard).layoutParams=it }
        portraitView.layoutParams=LinearLayout.LayoutParams(-1,(if(wide)230*density else minOf(260*density,available*.72f)).toInt())
    }
    override fun onConfigurationChanged(config: Configuration) {
        super.onConfigurationChanged(config)
        val root=findViewById<View>(R.id.root)
        root.post { adjustLayout(root.width,root.height);if(cameraWanted)startCamera() }
    }

    // ---------------- 生命周期：离开前台即释放相机和模型 ----------------
    override fun onResume() {
        super.onResume()
        if (cameraWanted && ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        }
    }

    override fun onPause() {
        generation++
        if (cameraActive) finishSession()
        cameraActive = false
        cameraProvider?.unbindAll()
        releaseModels()
        super.onPause()
    }

    override fun onStop() {
        cameraActive = false
        cameraProvider?.unbindAll()
        releaseModels()
        super.onStop()
    }

    override fun onDestroy() {
        cameraActive = false
        cameraProvider?.unbindAll()
        rows.forEach { it.anim?.cancel() }
        worker.execute {
            classifier?.close()
            classifier = null
            detector?.close()
            detector = null
        }
        worker.shutdown()
        reportWorker.shutdown()
        super.onDestroy()
    }
}

