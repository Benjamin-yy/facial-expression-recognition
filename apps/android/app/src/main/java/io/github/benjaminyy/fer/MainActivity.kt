package io.github.benjaminyy.fer

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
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
        private const val MIN_FRAME_MS = 50L     // 最多约 20 FPS
        private const val SMOOTH = 0.6f          // 概率指数平滑，与网页版一致
    }

    private lateinit var view: ImageView
    private lateinit var placeholder: TextView
    private lateinit var topLabel: TextView
    private lateinit var topConf: TextView
    private lateinit var status: TextView
    private lateinit var startBtn: Button
    private lateinit var switchBtn: Button
    private val rows = mutableListOf<Triple<TextView, ProgressBar, TextView>>()
    private lateinit var cfg: ModelConfig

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

    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(8, 19, 13); isFakeBoldText = true }
    private val boxPaint = Paint().apply { style = Paint.Style.STROKE; color = Color.rgb(62, 207, 142) }
    private val fillPaint = Paint().apply { style = Paint.Style.FILL; color = Color.argb(230, 62, 207, 142) }

    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) startCamera() else { cameraWanted = false; status.text = "需要摄像头权限才能实时识别，可以改用“选择照片”。" }
    }
    private val pickImage = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) runOnPhoto(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        view = findViewById(R.id.view)
        placeholder = findViewById(R.id.placeholder)
        topLabel = findViewById(R.id.topLabel)
        topConf = findViewById(R.id.topConf)
        status = findViewById(R.id.status)
        startBtn = findViewById(R.id.startBtn)
        switchBtn = findViewById(R.id.switchBtn)
        cfg = ModelConfig.load(this)
        buildBars()
        startBtn.setOnClickListener { if (cameraWanted) stopCamera() else requestCamera() }
        switchBtn.setOnClickListener {
            lensFacing = if (lensFacing == CameraSelector.LENS_FACING_FRONT) CameraSelector.LENS_FACING_BACK else CameraSelector.LENS_FACING_FRONT
            if (cameraWanted) startCamera()
        }
        findViewById<Button>(R.id.pickBtn).setOnClickListener {
            stopCamera()
            pickImage.launch("image/*")
        }
        status.text = "模型：${cfg.inputs.joinToString { "${it.first}(${it.second})" }} · ${cfg.classes.size} 类。点击“开启摄像头”或“选择照片”。"
    }

    private fun buildBars() {
        val box = findViewById<LinearLayout>(R.id.bars)
        val dp = resources.displayMetrics.density
        for (name in cfg.classesZh) {
            val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
            val lab = TextView(this).apply { text = name; setTextColor(Color.rgb(221, 221, 221)); textSize = 14f; width = (48 * dp).toInt() }
            val pb = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
                max = 1000; progressDrawable = ContextCompat.getDrawable(this@MainActivity, R.drawable.bar_progress)
            }
            val pct = TextView(this).apply { text = "0%"; setTextColor(Color.rgb(221, 221, 221)); textSize = 13f; gravity = Gravity.END; width = (44 * dp).toInt() }
            row.addView(lab)
            row.addView(pb, LinearLayout.LayoutParams(0, (10 * dp).toInt(), 1f).apply { marginStart = (6 * dp).toInt(); marginEnd = (6 * dp).toInt() })
            row.addView(pct)
            box.addView(row, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, (26 * dp).toInt()))
            rows += Triple(lab, pb, pct)
        }
    }

    private fun render(probs: FloatArray?) {
        if (probs == null) { topConf.text = "未检测到人脸"; return }
        var top = 0
        for (i in probs.indices) if (probs[i] > probs[top]) top = i
        rows.forEachIndexed { i, (lab, pb, pct) ->
            val v = probs.getOrElse(i) { 0f }
            pb.progress = (v * 1000).roundToInt()
            pct.text = "${(v * 100).roundToInt()}%"
            lab.setTextColor(if (i == top) Color.rgb(62, 207, 142) else Color.rgb(221, 221, 221))
        }
        topLabel.text = "${cfg.classesZh[top]} · ${cfg.classes[top]}"
        topConf.text = "置信度 ${"%.1f".format(probs[top] * 100)}%"
    }

    // ---------------- 模型（后台线程） ----------------
    private fun ensureModels(): EmotionClassifier {
        if (detector == null) {
            detector = FaceDetection.getClient(
                FaceDetectorOptions.Builder()
                    .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                    .setMinFaceSize(0.1f)
                    .build()
            )
        }
        classifier?.let { return it }
        runOnUiThread { status.text = "正在加载表情模型…" }
        val c = EmotionClassifier(applicationContext)
        classifier = c
        runOnUiThread { status.text = "模型已加载（${c.provider}）" }
        return c
    }

    private fun releaseModels() {
        worker.execute {
            classifier?.close()
            classifier = null
            smoothed = null
            System.gc()
        }
    }

    private fun detect(bmp: Bitmap): List<Face> =
        Tasks.await(detector!!.process(InputImage.fromBitmap(bmp, 0)))

    private fun annotate(src: Bitmap, face: Face?, label: String?): Bitmap {
        val out = if (src.isMutable) src else src.copy(Bitmap.Config.ARGB_8888, true)
        if (face == null) return out
        val c = Canvas(out)
        val r = RectF(face.boundingBox)
        boxPaint.strokeWidth = max(3f, out.width / 160f)
        c.drawRect(r, boxPaint)
        if (label != null) {
            labelPaint.textSize = max(28f, out.width / 18f)
            val tw = labelPaint.measureText(label)
            val th = labelPaint.textSize + 12f
            val y = max(0f, r.top - th)
            c.drawRect(r.left, y, r.left + tw + 16f, y + th, fillPaint)
            c.drawText(label, r.left + 8f, y + th - 10f, labelPaint)
        }
        return out
    }

    // ---------------- 摄像头 ----------------
    private fun requestCamera() {
        cameraWanted = true
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startCamera()
        else askCamera.launch(Manifest.permission.CAMERA)
    }

    private fun startCamera() {
        cameraWanted = true
        startBtn.text = "停止"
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
                            ResolutionStrategy(Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)
                        ).build()
                    )
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                val front = facing == CameraSelector.LENS_FACING_FRONT
                worker.execute { smoothed = null }
                analysis.setAnalyzer(worker) { proxy -> analyze(proxy, front) }
                provider.bindToLifecycle(this, sel(facing), analysis)
                cameraActive = true
                placeholder.visibility = View.GONE
                status.text = if (front) "前置摄像头已开启" else "后置摄像头已开启"
            } catch (e: Exception) {
                Log.e(TAG, "camera", e)
                cameraWanted = false
                cameraActive = false
                startBtn.text = "开启摄像头"
                status.text = "无法打开摄像头：${e.message}"
            }
        }, ContextCompat.getMainExecutor(this))
    }

    /** 停止摄像头：解绑相机并释放模型 */
    private fun stopCamera() {
        cameraWanted = false
        cameraActive = false
        cameraProvider?.unbindAll()
        startBtn.text = "开启摄像头"
        releaseModels()
    }

    private fun analyze(proxy: ImageProxy, front: Boolean) {
        try {
            if (!cameraActive) return
            val now = SystemClock.elapsedRealtime()
            if (now - lastFrame < MIN_FRAME_MS) return
            val dt = (now - lastFrame).coerceAtLeast(1)
            lastFrame = now
            val cls = ensureModels()
            val raw = proxy.toBitmap()
            val m = Matrix()
            m.postRotate(proxy.imageInfo.rotationDegrees.toFloat())
            if (front) m.postScale(-1f, 1f)      // 前置镜像显示（模型内部已做翻转 TTA，不影响结果）
            val bmp = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true)
            val faces = detect(bmp)
            val face = faces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }
            var label: String? = null
            if (face != null) {        // 只有检测到人脸才跑表情模型
                val p = cls.predict(bmp, RectF(face.boundingBox))
                val s = smoothed
                smoothed = if (s == null || s.size != p.size) p else FloatArray(p.size) { SMOOTH * s[it] + (1 - SMOOTH) * p[it] }
                val sp = smoothed!!
                var top = 0
                for (i in sp.indices) if (sp[i] > sp[top]) top = i
                label = "${cfg.classesZh[top]} ${(sp[top] * 100).roundToInt()}%"
            } else {
                smoothed = null
            }
            val out = annotate(bmp, face, label)
            val probs = smoothed?.copyOf()
            fps = 0.9f * fps + 0.1f * (1000f / dt)
            val meta = "${fps.roundToInt()} FPS · ${faces.size} 张人脸"
            runOnUiThread {
                if (cameraActive) {
                    view.setImageBitmap(out)
                    render(probs)
                    status.text = meta
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "analyze", e)
        } finally {
            proxy.close()
        }
    }

    // ---------------- 照片 ----------------
    private fun runOnPhoto(uri: Uri) {
        placeholder.visibility = View.GONE
        status.text = "正在识别…"
        worker.execute {
            try {
                val cls = ensureModels()
                val bmp = decodeImage(uri)
                val faces = detect(bmp)
                val face = faces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }
                var probs: FloatArray? = null
                var label: String? = null
                if (face != null) {
                    probs = cls.predict(bmp, RectF(face.boundingBox))
                    var top = 0
                    for (i in probs.indices) if (probs[i] > probs[top]) top = i
                    label = "${cfg.classesZh[top]} ${(probs[top] * 100).roundToInt()}%"
                }
                val out = annotate(bmp, face, label)
                runOnUiThread {
                    view.setImageBitmap(out)
                    render(probs)
                    status.text = if (face == null) "这张照片里没有检测到人脸。" else "检测到 ${faces.size} 张人脸，显示最大的一张。"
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

    // ---------------- 生命周期：离开前台即释放相机和模型 ----------------
    override fun onResume() {
        super.onResume()
        if (cameraWanted && ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        }
    }

    override fun onPause() {
        cameraActive = false
        cameraProvider?.unbindAll()
        releaseModels()
        super.onPause()
    }

    override fun onDestroy() {
        cameraActive = false
        cameraProvider?.unbindAll()
        worker.execute {
            classifier?.close()
            classifier = null
            detector?.close()
            detector = null
        }
        worker.shutdown()
        super.onDestroy()
    }
}
