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
import android.view.WindowManager
import android.provider.Settings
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
        private const val MIN_FRAME_MS = 50L      // 绝对上限约 20 FPS；实际上限由设置中的帧率决定
        private val FPS_CHOICES = intArrayOf(10, 15, 20)
        private val SMOOTH_NAMES = arrayOf("灵敏", "标准", "平稳")
        private val SMOOTH_STRENGTH = floatArrayOf(0.6f, 1f, 1.6f)
        /** 4.0 (like 3.2/3.3) ships exactly one model: the 3.1 fast (MobileFaceNet) model, byte-identical. */
        private const val MODEL_PRESET = "fast"
        /** Power saving keeps the same model and only lowers how often it runs. */
        private const val ECO_FPS = 5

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
    private lateinit var topConfBar: PillBar
    private lateinit var stateChip: TextView
    private lateinit var fpsTag: TextView
    private lateinit var status: TextView
    private lateinit var startBtn: TextView
    private lateinit var switchBtn: TextView
    private lateinit var pickBtn: TextView
    private val rows = mutableListOf<Row>()
    private lateinit var cfg: ModelConfig
    private lateinit var emoColors: IntArray    // 只读，后台线程画人脸框时也用
    private var activePage = 0
    private var sessionLimit = 0
    private var sessionTitle = "日常观察"
    private var deadline = 0L
    private val timerHandler = Handler(Looper.getMainLooper())
    private val timerTick = object: Runnable {
        override fun run() {
            if (!cameraWanted) return
            val left = ((deadline-SystemClock.elapsedRealtime()+999)/1000).coerceAtLeast(0)
            val elapsed = ((SystemClock.elapsedRealtime()-sessionStartedAt)/1000).coerceAtLeast(0)
            findViewById<TextView>(R.id.sessionModeBtn).text = if(deadline>0) "${sessionTitle} · 剩余 ${left}s"
                else "%s · %d:%02d ▾".format(Locale.ROOT, sessionTitle, elapsed/60, elapsed%60)
            if(deadline>0 && left==0L) { stopCamera(); selectPage(1); return }
            timerHandler.postDelayed(this,1000)
        }
    }
    private val studio by lazy { ReviewStudio(this) { shareReport(it) } }
    private var lastTop = -1
    private var modelInfo = ""
    @Volatile private var ecoMode = false
    private var keepAwake = true
    private var sessionStartedAt = 0L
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

    // 4.0 运动解释层（实验）：no learned model; computed only on frames the emotion model already processes (so 省电 lowers it too)
    @Volatile private var motionEnabled = true
    private val motion = MotionExplainer()          // worker thread only
    private var motionPatch: MotionPatch? = null    // worker thread only
    private val motionBarsUi = mutableListOf<PillBar>()
    private lateinit var motionRow: View
    private lateinit var motionBasis: TextView
    private lateinit var motionMap: MotionMapView
    private lateinit var motionStats: TextView

    // 所有模型推理都在这一个后台线程里做；分类器只在这个线程创建/使用/释放
    private val worker: ExecutorService = Executors.newSingleThreadExecutor()
    private var classifier: EmotionClassifier? = null
    private val stabilizers = mutableListOf<Stabilizer>()
    private var lastFrame = 0L
    private var fps = 0f
    private var lastCenters = listOf<android.graphics.PointF>()
    private val prefs by lazy { getSharedPreferences("emonexus", MODE_PRIVATE) }
    private var maxFps = 15
    private var smoothIndex = 1
    @Volatile private var multiFace = false
    private var accel = "cpu"

    private var detector: FaceDetector? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var lensFacing = CameraSelector.LENS_FACING_FRONT
    @Volatile private var cameraWanted = false
    @Volatile private var cameraActive = false


    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) startCamera() else {
            cameraWanted = false
            timerHandler.removeCallbacks(timerTick)
            setStartState(false)
            status.text = "相机权限未开启 · 仍可选择照片识别"
            explainCameraPermission()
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
        topConfBar = findViewById(R.id.topConfBar)
        topConfBar.color = ContextCompat.getColor(this, R.color.accent)
        stateChip = findViewById(R.id.stateChip)
        fpsTag = findViewById(R.id.fpsTag)
        status = findViewById(R.id.status)
        startBtn = findViewById(R.id.startBtn)
        switchBtn = findViewById(R.id.switchBtn)
        pickBtn = findViewById(R.id.pickBtn)

        findViewById<View>(R.id.previewCard).clipToOutline = true   // 取景画面裁成圆角
        // 3.1 users who picked 省电 keep the low-frequency behaviour; the model is now always the fast one.
        ecoMode = if (prefs.contains("eco_v32")) prefs.getBoolean("eco_v32", false) else prefs.getString("preset_v31", "") == "fast"
        keepAwake = prefs.getBoolean("keep_awake", true)
        maxFps = prefs.getInt("fps", 15); smoothIndex = prefs.getInt("smooth", 1).coerceIn(0, 2)
        multiFace = prefs.getBoolean("multi", false); accel = "cpu"
        motionEnabled = prefs.getBoolean("motion_v40", true)
        cfg = ModelConfig.load(this, MODEL_PRESET)
        require(cfg.classes == EmotionArt.CLASSES)
        timelineView = EmotionChart(this)
        findViewById<LinearLayout>(R.id.timelineHolder).addView(timelineView, LinearLayout.LayoutParams(-1, (130 * resources.displayMetrics.density).toInt()))
        portraitView = EmotionChart(this, true)
        findViewById<LinearLayout>(R.id.portraitHolder).addView(portraitView, LinearLayout.LayoutParams(-1, (250 * resources.displayMetrics.density).toInt()))
        portraitStats = findViewById(R.id.portraitStats)
        emoColors = IntArray(cfg.classes.size) { EmotionArt.COLORS[it] }
        modelInfo = presetName() + " · ${cfg.classes.size} 类"
        buildBars()
        buildMotionUi()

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
        tappable(findViewById(R.id.settingsBtn)) { showSettings() }
        tappable(findViewById(R.id.historyBtn)) { studio.archive() }
        tappable(findViewById(R.id.navLive)) { selectPage(0) }
        tappable(findViewById(R.id.navInsights)) { selectPage(1) }
        tappable(findViewById(R.id.navReview)) { studio.archive() }
        tappable(findViewById(R.id.sessionModeBtn)) { chooseSession() }
        tappable(findViewById(R.id.markBtn)) {
            val log=sessionLog
            if(cameraWanted && log?.mark()==true) { status.text="已标记 · ${log.markers.size}";refreshPortrait() }
            else status.text="暂无记录"
        }
        tappable(findViewById(R.id.reviewBtn)) { sessionLog?.let { studio.review(it.snapshot()) } }
        selectPage(0)
        tappable(findViewById(R.id.modelBtn)) { toggleEco() }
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

    private fun buildMotionUi() {
        motionRow = findViewById(R.id.motionRow)
        motionBasis = findViewById(R.id.motionBasis)
        motionStats = findViewById(R.id.motionStats)
        val box = findViewById<LinearLayout>(R.id.motionBars)
        val dp = resources.displayMetrics.density
        val secondary = ContextCompat.getColor(this, R.color.label_secondary)
        val accent = ContextCompat.getColor(this, R.color.accent)
        box.removeAllViews(); motionBarsUi.clear()
        MotionExplainer.GROUP_ZH.forEachIndexed { i, name ->
            box.addView(TextView(this).apply { text = name; textSize = 11f; setTextColor(secondary); maxLines = 1 },
                LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { if (i > 0) marginStart = (10 * dp).toInt() })
            val bar = PillBar(this).apply { color = accent }
            box.addView(bar, LinearLayout.LayoutParams(0, (6 * dp).toInt(), 1f).apply { marginStart = (5 * dp).toInt() })
            motionBarsUi += bar
        }
        motionMap = MotionMapView(this)
        findViewById<LinearLayout>(R.id.motionMapHolder).addView(motionMap, LinearLayout.LayoutParams(-1, (180 * dp).toInt()))
        applyMotionVisibility()
    }

    private fun applyMotionVisibility() {
        motionRow.visibility = if (motionEnabled) View.VISIBLE else View.GONE
        findViewById<View>(R.id.motionCard).visibility = if (motionEnabled) View.VISIBLE else View.GONE
    }

    /** 4.0: 眉/眼/鼻颊/嘴 motion bars and the rule-based 判断依据 line, below the result (never over the camera). */
    private fun renderMotion(r: Stabilizer.Result?, m: MotionExplainer.Result?, photo: Boolean) {
        if (!motionEnabled) return
        val ready = m != null && m.ready
        val groups = if (ready) m!!.groups else null
        motionBarsUi.forEachIndexed { i, b -> b.animateTo((groups?.getOrNull(i) ?: 0.0).toFloat()) }
        motionMap.regions = if (ready) m!!.regions else null
        motionBasis.text = when {
            photo -> "运动解释（实验）：照片只有一帧，没有运动信息"
            r == null || r.probs == null || r.index < 0 -> "运动解释（实验）：未检测到人脸"
            else -> MotionExplainer.explain(r.index, r.state == Stabilizer.State.UNCERTAIN, m)
        }
    }

    private fun render(r: Stabilizer.Result?, photo: Boolean = false, m: MotionExplainer.Result? = null) {
        val probs = r?.probs
        val micro = motionEnabled && r != null && MotionExplainer.isMicro(r.index, r.state == Stabilizer.State.UNCERTAIN, m)
        val motionVec = if (motionEnabled && m != null && m.ready) DoubleArray(13) { if (it < 12) m.regions[it] else m.head } else null
        renderMotion(r, m, photo)
        val recorded = sessionLog?.add(probs, SystemClock.elapsedRealtime(), photo, r?.index ?: -1, motionVec, micro) ?: false
        if (recorded) refreshPortrait()
        val secondary = ContextCompat.getColor(this, R.color.label_secondary)
        val labelColor = ContextCompat.getColor(this, R.color.label)
        if (r == null || probs == null || r.index < 0) {
            topLabel.text = "未检测到人脸"
            topSub.text = ""
            topEmoji.text = "🙂"
            lastTop = -1
            topConf.text = ""
            topConfBar.animateTo(0f)
            stateChip.visibility = View.GONE
            rows.forEach { row -> animateRow(row, 0f) }
            highlight(-1, secondary, labelColor)
            return
        }
        val k = r.index
        rows.forEachIndexed { i, row -> animateRow(row, probs.getOrElse(i) { 0f }) }
        val uncertain = r.state == Stabilizer.State.UNCERTAIN
        if (k != lastTop || uncertain != (lastTop == -2)) {
            highlight(if (uncertain) -1 else k, secondary, labelColor)
            topEmoji.text = if (uncertain) "…" else EmotionArt.EMOJI[k]
            topEmoji.backgroundTintList = ColorStateList.valueOf(if (uncertain) ContextCompat.getColor(this, R.color.fill) else
                Color.argb(60, Color.red(emoColors[k]), Color.green(emoColors[k]), Color.blue(emoColors[k])))
            topConf.setTextColor(if (uncertain) secondary else emoColors[k])
            topConfBar.color = if (uncertain) secondary else emoColors[k]
            topLabel.animate().cancel(); topLabel.alpha = .35f; topLabel.animate().alpha(1f).setDuration(220).start()
            topEmoji.animate().cancel(); topEmoji.scaleX = .82f; topEmoji.scaleY = .82f
            topEmoji.animate().scaleX(1f).scaleY(1f).setDuration(260).setInterpolator(OvershootInterpolator(2.2f)).start()
            lastTop = if (uncertain) -2 else k
        }
        topLabel.text = Stabilizer.headline(r)
        var top = 0
        for (i in probs.indices) if (probs[i] > probs[top]) top = i
        topSub.text = cfg.classes[k]
        topConf.text = "${(probs[k] * 100).roundToInt()}%"
        topConfBar.animateTo(if (uncertain) 0f else probs[k])
        val chip = if (micro) "微动" else ""
        stateChip.text = chip; stateChip.visibility = if (chip.isEmpty()) View.GONE else View.VISIBLE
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
        r.bar.animateTo(target)
        val value = (target * 100).roundToInt().toString() + "%"
        if (r.pct.text.toString() != value) r.pct.text = value
    }

    private fun showResultCard(show: Boolean) { /* v2.2: result bar lives outside the camera view and stays visible */ }

    private fun resetResults() {
        lastTop = -1
        topLabel.text = "准备就绪"
        topSub.text = "等待检测人脸"
        topEmoji.text = "🙂"
        stateChip.visibility = View.GONE
        faceOverlay.clear()
        topConf.text = ""
        topConfBar.animateTo(0f)
        rows.forEach { animateRow(it, 0f) }
        highlight(-1, ContextCompat.getColor(this, R.color.label_secondary), ContextCompat.getColor(this, R.color.label))
        motionBarsUi.forEach { it.animateTo(0f) }
        if (::motionMap.isInitialized) motionMap.regions = null
        if (::motionBasis.isInitialized) motionBasis.text = "运动解释（实验）：开始识别后显示眉、眼、鼻颊、嘴的局部运动"
        showResultCard(false)
    }

    private fun showAbout() {
        val d = Dialog(this, R.style.AboutDialog)
        d.setContentView(R.layout.sheet_about)
        d.window?.apply {
            setLayout(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            setGravity(Gravity.BOTTOM)
        }

        val version = (try { packageManager.getPackageInfo(packageName, 0).versionName } catch (_: Exception) { null }) ?: "4.0"
        d.findViewById<TextView>(R.id.aboutVersion)?.text = "版本 $version"
        val bytes = try { assets.openFd("model/models/mbf/emotion.onnx").use { it.length } } catch (_: Exception) { -1L }
        d.findViewById<TextView>(R.id.aboutModel)?.text = cfg.name + " · 极速模型（唯一）\n" +
            "输入 ${cfg.inputs.firstOrNull()?.second ?: 112}px" + (if (bytes > 0) " · %.2f MB".format(Locale.ROOT, bytes / 1048576.0) else "") +
            " · 仅在本机运行\nSHA-256 ${cfg.sha256.take(16)}…\n\n" + cfg.classesZh.joinToString(" · ") +
            "\n\n" + (if (ecoMode) "当前：省电 · 每秒最多识别 $ECO_FPS 次" else "当前：极速 · 每秒最多识别 $maxFps 次") +
            "\n运动解释层（实验）：" + (if (motionEnabled) "已开启" else "已关闭") + " · 光流规则统计，无额外模型\n识别结果仅为表情模型输出，不代表真实情绪"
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
        val c = EmotionClassifier(applicationContext, MODEL_PRESET, accel)
        classifier = c
        runOnUiThread { status.text = presetName() + " · " + c.provider }

        return c
    }

    private fun releaseModels() {
        worker.execute {
            classifier?.close()
            classifier = null
            stabilizers.clear()
            motion.reset()
            motionPatch?.close(); motionPatch = null
        }
    }

    private fun detect(bmp: Bitmap): List<Face> =
        Tasks.await(detector!!.process(InputImage.fromBitmap(bmp, 0)))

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
                worker.execute { stabilizers.clear(); lastCenters = emptyList(); motion.reset() }
                analysis.setAnalyzer(worker) { proxy -> analyze(proxy, front) }
                val preview = Preview.Builder().setTargetAspectRatio(androidx.camera.core.AspectRatio.RATIO_4_3).build().also { it.setSurfaceProvider(cameraPreview.surfaceProvider) }
                provider.bindToLifecycle(this, sel(facing), preview, analysis)
                cameraActive = true
                placeholder.visibility = View.GONE
                cameraPreview.alpha = 0f
                cameraPreview.animate().alpha(1f).setDuration(260).start()
                setKeepAwake(true)
                status.text = if (ecoMode) "识别中 · 省电" else "识别中"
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
        timerHandler.removeCallbacks(timerTick)
        finishSession()
        val wasOn = cameraWanted
        cameraWanted = false
        cameraActive = false
        cameraProvider?.unbindAll()
        setKeepAwake(false)
        setStartState(false)
        cameraPreview.visibility = View.GONE
        fpsTag.visibility = View.GONE
        latestFrame?.let { view.setImageBitmap(it); view.visibility = View.VISIBLE }
        faceOverlay.fillCenter = false   // the still frame is shown fitCenter
        findViewById<TextView>(R.id.sessionModeBtn).text = sessionTitle + " ▾"
        if (wasOn) {
            status.text = "已停止 · 相机与模型已释放"
            releaseModels()
        }
    }

    private fun newStabilizer() = Stabilizer.fromConfig(cfg, SMOOTH_STRENGTH[smoothIndex])

    /** Keeps each stabiliser attached to the nearest face of the previous frame (multi-face mode). */
    private fun orderFaces(faces: List<Face>): List<Face> {
        if (faces.size < 2 || lastCenters.isEmpty()) return faces
        return faces.sortedBy { f -> lastCenters.minOf { c -> kotlin.math.hypot(f.boundingBox.exactCenterX() - c.x, f.boundingBox.exactCenterY() - c.y) } }
    }

    private fun tagFor(r: Stabilizer.Result): String =
        if (r.state == Stabilizer.State.UNCERTAIN || r.probs == null) "识别中…" else cfg.classesZh[r.index] + " " + (r.probs[r.index] * 100).roundToInt() + "%"

    private fun analyze(proxy: ImageProxy, front: Boolean) {
        try {
            if (!cameraActive) return
            val token = generation
            val now = SystemClock.elapsedRealtime()
            val minInterval = maxOf(analysisIntervalMs, 1000L / (if (ecoMode) minOf(maxFps, ECO_FPS) else maxFps))
            if (now - lastFrame < minInterval || uiPending) return
            val workStarted = SystemClock.elapsedRealtime()
            val dt = (now - lastFrame).coerceAtLeast(1)
            lastFrame = now
            val cls = ensureModels()
            val raw = proxy.toBitmap()
            val m = Matrix()
            m.postRotate(proxy.imageInfo.rotationDegrees.toFloat())
            if (front) m.postScale(-1f, 1f)      // 前置镜像显示
            val bmp = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true)
            if (bmp !== raw) raw.recycle()
            val detected = detect(bmp).sortedByDescending { it.boundingBox.width() * it.boundingBox.height() }
            val faces = orderFaces(detected.take(if (multiFace) 3 else 1))
            while (stabilizers.size < 3) stabilizers += newStabilizer()
            val results = faces.mapIndexed { i, face -> stabilizers[i].update(cls.predict(bmp, RectF(face.boundingBox), face.allLandmarks)) }
            for (i in faces.size until stabilizers.size) stabilizers[i].update(null)
            lastCenters = faces.map { android.graphics.PointF(it.boundingBox.exactCenterX(), it.boundingBox.exactCenterY()) }
            var motionMs = -1.0
            val motionResult = if (motionEnabled && faces.isNotEmpty()) {
                val started = System.nanoTime()
                val mp = motionPatch ?: MotionPatch().also { motionPatch = it }
                val res = motion.update(mp.sample(bmp, mp.eyes(faces[0])), now / 1000.0)
                motionMs = (System.nanoTime() - started) / 1e6
                res
            } else { motion.reset(); null }
            val overlay = faces.mapIndexed { i, f ->
                val r = results[i]
                FaceOverlay.Face(RectF(f.boundingBox), tagFor(r), if (r.state == Stabilizer.State.UNCERTAIN) Color.WHITE else emoColors[r.index])
            }
            val main = results.firstOrNull()
            val workMs = SystemClock.elapsedRealtime() - workStarted
            fps = if (fps == 0f) 1000f / dt else .9f * fps + .1f * 1000f / dt
            analysisIntervalMs = (workMs * 11 / 10).coerceIn(MIN_FRAME_MS, 280L)
            val info = "${fps.roundToInt()} fps · ${workMs} ms" + (if (motionMs >= 0) " · 运动 %.1f ms".format(Locale.ROOT, motionMs) else "")
            uiPending = true
            runOnUiThread {
                try {
                    if (cameraActive && token == generation) {
                        val old = latestFrame
                        latestFrame = bmp
                        faceOverlay.fillCenter = true
                        faceOverlay.update(overlay, bmp.width, bmp.height)
                        fpsTag.text = info; fpsTag.visibility = View.VISIBLE
                        render(main, false, motionResult)
                        old?.takeIf { it !== bmp && !it.isRecycled }?.recycle()
                    } else bmp.recycle()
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
        faceOverlay.clear()
        view.visibility = View.VISIBLE
        view.scaleType = ImageView.ScaleType.FIT_CENTER
        status.text = "正在识别…"
        worker.execute {
            try {
                val cls = ensureModels()
                val bmp = decodeImage(uri)
                val faces = detect(bmp).sortedByDescending { it.boundingBox.width() * it.boundingBox.height() }.take(if (multiFace) 3 else 1)
                val results = faces.map { f -> newStabilizer().single(cls.predict(bmp, RectF(f.boundingBox), f.allLandmarks)) }
                val overlay = faces.mapIndexed { i, f -> FaceOverlay.Face(RectF(f.boundingBox), tagFor(results[i]),
                    if (results[i].state == Stabilizer.State.UNCERTAIN) Color.WHITE else emoColors[results[i].index]) }
                runOnUiThread {
                    if (token != generation) { bmp.recycle();return@runOnUiThread }
                    latestFrame = bmp
                    view.setImageBitmap(bmp)
                    faceOverlay.visibility = View.VISIBLE
                    faceOverlay.fillCenter = false
                    faceOverlay.update(overlay, bmp.width, bmp.height)
                    if (results.isEmpty()) { resetResults(); render(null) } else render(results[0], true)
                    finishSession()
                    status.text = if (faces.isEmpty()) "未检测到人脸" else "识别完成 · ${faces.size} 张人脸"
                }
                releaseModels()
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
    private fun presetName() = if (ecoMode) "极速模型 · 省电" else "极速模型"
    private fun updateModelButton() { findViewById<TextView>(R.id.modelBtn).text = if (ecoMode) "省电" else "极速" }
    /** Same model either way; power saving only lowers how often the model runs. */
    private fun toggleEco() {
        setEco(!ecoMode)
        status.text = if (ecoMode) "已开启省电 · 同一模型，每秒最多识别 $ECO_FPS 次" else "已切回极速 · 每秒最多识别 $maxFps 次"
    }
    private fun setEco(on: Boolean) {
        ecoMode = on
        prefs.edit().putBoolean("eco_v32", on).apply()
        modelInfo = presetName() + " · ${EmotionArt.N} 类"
        updateModelButton()
    }
    private fun setKeepAwake(on: Boolean) {
        if (on && keepAwake) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }
    /** Clear guidance when the camera permission is refused, with a direct way to the system setting. */
    private fun explainCameraPermission() {
        if (shouldShowRequestPermissionRationale(Manifest.permission.CAMERA)) return
        AlertDialog.Builder(this).setTitle("需要相机权限")
            .setMessage("实时识别需要使用相机。画面只在本机处理，不会上传。\n\n可以在系统设置 › 权限中开启相机；也可以继续用“照片”识别图片。")
            .setPositiveButton("去设置") { _, _ ->
                try {
                    startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", packageName, null)))
                } catch (_: Exception) { status.text = "请在系统设置中开启相机权限" }
            }
            .setNegativeButton("稍后", null).show()
    }
    private fun beginSession(mode: String) {
        generation++
        sessionStartedAt = SystemClock.elapsedRealtime()
        sessionLog = SessionLog(mode, presetName(), sessionStartedAt).apply { title=sessionTitle }
        timerHandler.removeCallbacks(timerTick)
        deadline=if(mode=="camera" && sessionLimit>0) SystemClock.elapsedRealtime()+sessionLimit*1000L else 0L
        if(mode=="camera")timerHandler.postDelayed(timerTick,1000)
        reportFolder = null; reportReady = false; pendingOpenReport = false
        view.setImageDrawable(null)
        latestFrame?.takeIf { !it.isRecycled }?.recycle()
        latestFrame = null; lastTop = -1
        resetResults()
        refreshPortrait()
    }
    private fun refreshPortrait() {
        timelineView.log = sessionLog; portraitView.log = sessionLog
        refreshMotionStats()
        val s = sessionLog?.summary()
        portraitStats.text = if (s == null || s.n == 0) "暂无记录 · 开始识别或选择一张照片后，这里会生成本次的七维情绪画像与小结"
            else "有效采样 " + s.n + " 次  ·  观察 " + "%.1f".format(Locale.ROOT,s.duration) + " 秒\n平均得分 " +
                "%.0f%%".format(Locale.ROOT,s.confidence*100) + "  ·  预测稳定度 " +
                (s.stability?.let { "%.0f%%".format(Locale.ROOT,it*100) } ?: "—") + "  ·  标签切换 " +
                (s.flipsPerMin?.let { "%.1f 次/分".format(Locale.ROOT,it) } ?: "—") + "\n" + topShares(s) + "\n\n" + sessionLog!!.narrative()
    }
    private fun refreshMotionStats() {
        if (!::motionStats.isInitialized) return
        val m = sessionLog?.motionSummary()
        motionStats.text = if (m == null || m.n == 0) "暂无运动记录 · 开始实时识别后，这里显示 12 个区域的局部运动；照片模式没有运动信息"
            else "本次 ${m.n} 个采样带运动数据 · 微动 ${m.micro} 次\n平均运动  " +
                (0 until 4).joinToString("  ·  ") { MotionExplainer.GROUP_ZH[it] + " " + (m.groups[it] * 100).roundToInt() + "%" }
    }
    /** 本次各表情显示占比前三，帮助快速了解这一程。 */
    private fun topShares(s: SessionLog.Summary): String =
        "表情占比  " + (0 until EmotionArt.N).sortedByDescending { s.shares[it] }.take(3).filter { s.shares[it] > 0f }
            .joinToString("  ·  ") { EmotionArt.ZH[it] + " " + (s.shares[it] * 100).roundToInt() + "%" }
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
                File(dir,"report.html").writeText(studio.report(log.json()), Charsets.UTF_8)
                File(dir,"timeline.csv").writeText(log.csv(), Charsets.UTF_8)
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
        if(cameraWanted)stopCamera()
        finishSession()
        val log=sessionLog
        if(log==null || log.summary().n==0) { status.text="暂无记录";return }
        if(!reportReady) { pendingOpenReport=true;status.text="正在生成报告…";return }
        studio.review(log.snapshot(),reportFolder)
    }
    private fun shareReport(dir: File) {
        val uris = arrayListOf<Uri>()
        for (name in listOf("report.html","portrait.png","data.json","timeline.csv").filter { File(dir,it).isFile })
            uris += FileProvider.getUriForFile(this, packageName + ".files",File(dir,name))
        if (uris.isEmpty()) { status.text="正在生成报告…";return }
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
                    if (result == PixelCopy.SUCCESS) saveBitmap(EmotionArt.watermark(image))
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
            saveBitmap(EmotionArt.watermark(image))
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


    // ---------------- 设置与历史 ----------------
    private fun showSettings() {
        val dp = resources.displayMetrics.density
        val box = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding((22*dp).toInt(), (8*dp).toInt(), (22*dp).toInt(), 0) }
        fun title(t: String) = TextView(this).apply { text = t; textSize = 13f; setTypeface(null, Typeface.BOLD); letterSpacing = .04f
            setTextColor(ContextCompat.getColor(this@MainActivity, R.color.accent)); setPadding(0, (16*dp).toInt(), 0, (4*dp).toInt()) }
        fun group(options: Array<String>, selected: Int): android.widget.RadioGroup = android.widget.RadioGroup(this).apply {
            orientation = android.widget.RadioGroup.HORIZONTAL
            options.forEachIndexed { i, o -> addView(android.widget.RadioButton(this@MainActivity).apply { text = o; id = 1000 + i; isChecked = i == selected }) }
        }
        box.addView(title("最高帧率"))
        val fpsGroup = group(FPS_CHOICES.map { "$it fps" }.toTypedArray(), FPS_CHOICES.indexOf(maxFps).coerceAtLeast(1)); box.addView(fpsGroup)
        box.addView(title("结果响应"))
        val smoothGroup = group(SMOOTH_NAMES, smoothIndex); box.addView(smoothGroup)
        val multi = android.widget.CheckBox(this).apply { text = "多人识别 · 最多 3 人"; isChecked = multiFace }
        box.addView(title("人脸")); box.addView(multi)
        val eco = android.widget.CheckBox(this).apply { text = "省电模式 · 同一模型，每秒最多识别 $ECO_FPS 次"; isChecked = ecoMode }
        val awake = android.widget.CheckBox(this).apply { text = "识别时保持屏幕常亮"; isChecked = keepAwake }
        box.addView(title("耗电与屏幕")); box.addView(eco); box.addView(awake)
        val motionBox = android.widget.CheckBox(this).apply { text = "运动解释层（实验）· 眉眼鼻嘴的局部运动与判断依据"; isChecked = motionEnabled }
        box.addView(title("实验功能")); box.addView(motionBox)
        box.addView(TextView(this).apply {
            text = "只在模型已处理的画面上计算光流，不增加额外模型；省电模式下随识别频率一起降低。不是论文中训练好的微表情分类器，仅供参考。"; textSize = 12f
            setTextColor(ContextCompat.getColor(this@MainActivity, R.color.label_secondary))
        })
        box.addView(TextView(this).apply {
            text = "模型：${cfg.name}（极速，唯一）· 仅在本机运行"; textSize = 12f
            setTextColor(ContextCompat.getColor(this@MainActivity, R.color.label_secondary)); setPadding(0, (14*dp).toInt(), 0, (6*dp).toInt())
        })
        AlertDialog.Builder(this).setTitle("设置").setView(android.widget.ScrollView(this).apply { addView(box) })
            .setPositiveButton("保存") { _, _ ->
                maxFps = FPS_CHOICES[(fpsGroup.checkedRadioButtonId - 1000).coerceIn(0, 2)]
                smoothIndex = (smoothGroup.checkedRadioButtonId - 1000).coerceIn(0, 2)
                val newAccel = "cpu"
                multiFace = multi.isChecked
                keepAwake = awake.isChecked
                motionEnabled = motionBox.isChecked
                applyMotionVisibility()
                val root = findViewById<View>(R.id.root); root.post { adjustLayout(root.width, root.height) }
                setEco(eco.isChecked)
                setKeepAwake(cameraActive)
                prefs.edit().putBoolean("motion_v40", motionEnabled).putBoolean("keep_awake", keepAwake).putInt("fps", maxFps).putInt("smooth", smoothIndex).putBoolean("multi", multiFace).putString("accel", newAccel).apply()
                val reload = newAccel != accel
                accel = newAccel
                worker.execute { stabilizers.clear(); motion.reset(); if (reload) { classifier?.close(); classifier = null } }
                status.text = "设置已保存"
            }.setNegativeButton("取消", null).show()
    }

    private fun chooseSession() {
        val names=arrayOf("日常观察 · 自由时长","专注片刻 · 30 秒","演讲练习 · 60 秒","深度观察 · 3 分钟")
        AlertDialog.Builder(this).setTitle("观察方式").setItems(names) { _,i ->
            if(cameraWanted)stopCamera()
            sessionTitle=arrayOf("日常观察","专注片刻","演讲练习","深度观察")[i]
            sessionLimit=intArrayOf(0,30,60,180)[i]
            findViewById<TextView>(R.id.sessionModeBtn).text=sessionTitle+" ▾"
        }.setNegativeButton("取消",null).show()
    }
    private fun selectPage(page: Int) {
        activePage=page
        for((id,i) in listOf(R.id.navLive to 0,R.id.navInsights to 1)) {
            findViewById<TextView>(id).apply {
                setTextColor(ContextCompat.getColor(this@MainActivity,if(i==page)R.color.accent else R.color.label_secondary))
                setBackgroundResource(if(i==page)R.drawable.card_surface else android.R.color.transparent)
            }
        }
        val root=findViewById<View>(R.id.root)
        if(root.width>0)adjustLayout(root.width,root.height)
        findViewById<android.widget.ScrollView>(R.id.contentScroll).smoothScrollTo(0,0)
    }

    private fun adjustLayout(width: Int, height: Int) {
        if (width <= 0 || height <= 0) return
        val density=resources.displayMetrics.density
        val wide=width/density >= 700
        val columns=findViewById<LinearLayout>(R.id.contentColumns)
        val capture=findViewById<LinearLayout>(R.id.captureColumn)
        val insights=findViewById<LinearLayout>(R.id.insightsColumn)
        columns.orientation=if(wide)LinearLayout.HORIZONTAL else LinearLayout.VERTICAL
        capture.visibility=if(wide||activePage==0)View.VISIBLE else View.GONE
        insights.visibility=if(wide||activePage==1)View.VISIBLE else View.GONE
        val gap=(12*density).toInt()
        val available=if(wide)(width-36*density)*.58f else width-24*density
        capture.layoutParams=LinearLayout.LayoutParams(if(wide)0 else -1,-2,if(wide)1.4f else 0f).apply { marginEnd=if(wide)gap else 0 }
        insights.layoutParams=LinearLayout.LayoutParams(if(wide)0 else -1,-2,if(wide)1f else 0f)
        // Camera as large as possible: everything except header, result bar and controls
        val chrome=(56+20+84+80+24+(if(motionEnabled)46 else 0))*density
        val maxH=max(200*density,height-chrome)
        // 4.0: on phones keep the camera dominant but leave room for the result card (incl. the motion row) above the fold
        val fullChrome=(60+52+50+10+20+84+12+(if(motionEnabled)130 else 84))*density
        val phoneH=minOf(maxH,max(height*.44f,height-fullChrome))
        val previewHeight=if(wide) maxH else minOf(available*4f/3f,phoneH)
        findViewById<View>(R.id.previewCard).layoutParams.let { it.height=previewHeight.toInt();findViewById<View>(R.id.previewCard).layoutParams=it }
        portraitView.layoutParams=LinearLayout.LayoutParams(-1,(if(wide)230*density else minOf(280*density,available*.8f)).toInt())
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
        setKeepAwake(false)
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
        timerHandler.removeCallbacks(timerTick)
        worker.shutdown()
        reportWorker.shutdown()
        super.onDestroy()
    }
}
