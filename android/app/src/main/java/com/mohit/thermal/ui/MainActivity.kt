package com.mohit.thermal.ui

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Matrix
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.MediaStoreOutputOptions
import androidx.camera.video.Quality
import androidx.camera.video.QualitySelector
import androidx.camera.video.Recorder
import androidx.camera.video.Recording
import androidx.camera.video.VideoCapture
import androidx.camera.video.VideoRecordEvent
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.FiberManualRecord
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment as UiAlign
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.mohit.thermal.ThermalController
import com.mohit.thermal.align.Alignment
import com.mohit.thermal.align.AlignmentStore
import com.mohit.thermal.align.AutoAlign
import com.mohit.thermal.capture.MediaSaver
import com.mohit.thermal.capture.CameraIntrinsics
import com.mohit.thermal.depth.DepthEstimator
import com.mohit.thermal.depth.DepthMap
import com.mohit.thermal.depth.DepthWarp
import com.mohit.thermal.capture.ThermalStreamWriter
import com.mohit.thermal.render.Palette
import com.mohit.thermal.update.UpdateCard
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.util.concurrent.Executors
import kotlin.math.ln
import kotlin.math.exp
import kotlin.math.roundToInt

class MainActivity : ComponentActivity() {
    private lateinit var thermal: ThermalController

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        thermal = ThermalController(applicationContext)
        thermal.start()
        // Opened by plugging the camera in (USB_DEVICE_ATTACHED intent filter)
        intent?.getParcelableExtra<android.hardware.usb.UsbDevice>(android.hardware.usb.UsbManager.EXTRA_DEVICE)?.let { thermal.connect(it) }
        setContent { MaterialTheme(colorScheme = darkColorScheme()) { ThermalScreen(thermal) } }
    }

    override fun onDestroy() {
        thermal.stop()
        super.onDestroy()
    }
}

enum class ViewMode(val label: String) { FUSION("Fusion"), THERMAL("Thermal"), CAMERA("Camera"), DEPTH("Depth"), CAM_DEPTH("Cam+Depth") }

/** Depth map (metres) → colour bitmap: near = warm, far = cool, log scale 0.3–6 m. */
private fun depthBitmap(m: DepthMap): android.graphics.Bitmap {
    val w = m.w; val h = m.h; val d = m.z
    val lut = Palette.RAINBOW.lut
    val lo = kotlin.math.ln(0.3f); val hi = kotlin.math.ln(6f)
    val px = IntArray(w * h) { i ->
        val v = ((hi - kotlin.math.ln(d[i].coerceIn(0.3f, 6f))) / (hi - lo) * 255f).toInt().coerceIn(0, 255)
        lut[v]
    }
    return android.graphics.Bitmap.createBitmap(px, w, h, android.graphics.Bitmap.Config.ARGB_8888)
}

// Distance slider: log scale 0.2 m … 10 m, last 5% = infinity
private fun sliderToDist(s: Float): Float = if (s >= 0.97f) Float.POSITIVE_INFINITY else exp(ln(0.2f) + s / 0.97f * (ln(10f) - ln(0.2f)))
private fun distToSlider(z: Float): Float = if (z.isInfinite()) 1f else ((ln(z) - ln(0.2f)) / (ln(10f) - ln(0.2f)) * 0.97f).coerceIn(0f, 0.97f)
private fun fmtDist(z: Float) = if (z.isInfinite()) "∞" else if (z < 1f) "${(z * 100).roundToInt()} cm" else "%.1f m".format(z)

@Composable
fun ThermalScreen(thermal: ThermalController) {
    val ctx = LocalContext.current
    val lifecycle = LocalLifecycleOwner.current
    val store = remember { AlignmentStore(ctx) }
    var align by remember { mutableStateOf(store.load()) }
    var dist by remember { mutableFloatStateOf(store.distanceM) }
    var mode by remember { mutableStateOf(ViewMode.FUSION) }
    var opacity by remember { mutableFloatStateOf(0.6f) }
    var palette by remember { mutableStateOf(Palette.IRON) }
    var calibrating by remember { mutableStateOf(false) }
    var autoTrack by remember { mutableStateOf(false) }
    var showSettings by remember { mutableStateOf(false) }
    val prefs = remember { ctx.getSharedPreferences("ui", android.content.Context.MODE_PRIVATE) }
    var depthOn by remember { mutableStateOf(prefs.getBoolean("depth", true)) }
    var showHidden by remember { mutableStateOf(prefs.getBoolean("showHidden", false)) }
    val depthEst = remember { DepthEstimator(ctx.applicationContext) }
    val camInfo = remember { CameraIntrinsics.read(ctx) }
    val depthStatus by depthEst.status.collectAsState()
    val depthProgress by depthEst.progress.collectAsState()
    val depthMap = remember { java.util.concurrent.atomic.AtomicReference<DepthMap?>(null) }
    var depthRes by remember { mutableStateOf(DepthEstimator.RESOLUTIONS.firstOrNull { it.tag == prefs.getString("depthRes", "288x384") } ?: DepthEstimator.RESOLUTIONS[1]) }
    var depthFps by remember { mutableStateOf(prefs.getInt("depthFps", 10)) }
    var gpuFp16 by remember { mutableStateOf(prefs.getBoolean("gpuFp16", false)) }
    val depthVersion = remember { kotlinx.coroutines.flow.MutableStateFlow(0) }
    val depthVer by depthVersion.collectAsState()
    var depthBmp by remember { mutableStateOf<android.graphics.Bitmap?>(null) }
    val warp = remember { DepthWarp() }
    var warped by remember { mutableStateOf<android.graphics.Bitmap?>(null) }
    LaunchedEffect(depthOn, depthRes) { if (depthOn) depthEst.prepare(depthRes) }
    LaunchedEffect(depthFps) { depthEst.maxFps = depthFps }
    LaunchedEffect(gpuFp16) { if (depthEst.gpuFp16 != gpuFp16) { depthEst.gpuFp16 = gpuFp16; if (depthOn) depthEst.prepare(depthRes, force = true) } }
    LaunchedEffect(Unit) { depthEst.onDepth = { m -> depthMap.set(m); depthVersion.value++ } }
    val depthActive = remember { java.util.concurrent.atomic.AtomicBoolean(false) }   // read by the camera thread
    LaunchedEffect(depthOn) { depthActive.set(depthOn); if (!depthOn) depthMap.set(null) }
    var box by remember { mutableStateOf(IntSize.Zero) }
    var spot by remember { mutableStateOf<Offset?>(null) }
    var recording by remember { mutableStateOf<Recording?>(null) }
    var pairMode by remember { mutableStateOf(false) }
    var pairCount by remember { mutableStateOf(0) }
    var pairInterval by remember { mutableFloatStateOf(2f) }
    var camGranted by remember { mutableStateOf(ContextCompat.checkSelfPermission(ctx, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) }
    val status by thermal.status.collectAsState()
    val tv by thermal.view.collectAsState()

    val importCal = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) runCatching {
            val text = ctx.contentResolver.openInputStream(uri)!!.bufferedReader().use { it.readText() }
            align = store.importStereo(text)
            toast(ctx, "Stereo calibration loaded: baseline %.0f mm, RMS %.2f px".format(align.stereo!!.baselineMm, align.stereo!!.rmsPx))
        }.onFailure { toast(ctx, "Not a valid calibration.json: ${it.message}") }
    }
    val permLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { camGranted = it[Manifest.permission.CAMERA] == true }
    // Auto-update: on launch, if a newer CI build exists, download + install it right away (silent after first approval)
    LaunchedEffect(Unit) {
        val r = com.mohit.thermal.update.Updater.check(ctx)
        if (r != null) {
            if (com.mohit.thermal.update.Updater.canInstall(ctx)) com.mohit.thermal.update.Updater.install(ctx, r.apkUrl)
            else { toast(ctx, "Update build ${r.build} available — allow installs from this app to auto-update"); com.mohit.thermal.update.Updater.openInstallPermission(ctx) }
        }
    }
    LaunchedEffect(Unit) { if (!camGranted) permLauncher.launch(arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO)) }
    LaunchedEffect(palette) { thermal.palette = palette }
    LaunchedEffect(align.quarterTurns, align.mirror) { thermal.quarterTurns = align.quarterTurns; thermal.mirror = align.mirror }

    // CameraX use cases: all 4:3 so preview, photo and analysis share the full-sensor field of view.
    val ratio43 = remember { ResolutionSelector.Builder().setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY).build() }
    val previewView = remember { PreviewView(ctx).apply { scaleType = PreviewView.ScaleType.FIT_CENTER; implementationMode = PreviewView.ImplementationMode.COMPATIBLE } }
    val imageCapture = remember { ImageCapture.Builder().setResolutionSelector(ratio43).setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY).build() }
    val analysis = remember { ImageAnalysis.Builder().setResolutionSelector(ResolutionSelector.Builder().setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY).build()).setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888).build() }
    val videoCapture = remember { VideoCapture.withOutput(Recorder.Builder().setQualitySelector(QualitySelector.from(Quality.HD)).setAspectRatio(androidx.camera.core.AspectRatio.RATIO_4_3).build()) }
    val luma = remember { java.util.concurrent.atomic.AtomicReference<Triple<ByteArray, Int, Int>?>(null) }
    val exec = remember { Executors.newSingleThreadExecutor() }

    DisposableEffect(camGranted) {
        if (!camGranted) return@DisposableEffect onDispose {}
        val fut = ProcessCameraProvider.getInstance(ctx)
        fut.addListener({
            val provider = fut.get()
            val preview = Preview.Builder().setResolutionSelector(ratio43).build().also { it.surfaceProvider = previewView.surfaceProvider }
            analysis.setAnalyzer(exec) { img ->
                val up = uprightBitmap(img); img.close()
                luma.set(lumaOf(up))
                if (depthActive.get()) depthEst.submit(up)
            }
            provider.unbindAll()
            runCatching { provider.bindToLifecycle(lifecycle, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageCapture, analysis, videoCapture) }
                .onFailure { provider.bindToLifecycle(lifecycle, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageCapture, analysis) }
        }, ContextCompat.getMainExecutor(ctx))
        onDispose { runCatching { fut.get().unbindAll() } }
    }

    // Continuous auto-distance, smoothed:
    //  * every 0.5 s find the best distance in 0.3–5 m,
    //  * accept it only if it beats the current distance's score by a clear margin (hysteresis),
    //  * take the median of the last 5 accepted estimates (drops one-off false locks),
    //  * glide towards it in 1/Z (parallax is linear in 1/Z) at ~30 fps instead of snapping.
    var autoTarget by remember { mutableFloatStateOf(Float.NaN) }
    LaunchedEffect(autoTrack) {
        val recent = ArrayDeque<Float>()
        while (autoTrack) {
            val l = luma.get(); val v = thermal.view.value
            val cur = if (dist.isInfinite()) 5f else dist.coerceIn(0.3f, 5f)
            if (l != null && v.celsius != null) {
                val (bz, bs, cs) = withContext(Dispatchers.Default) {
                    AutoAlign.bestWithCurrent(l.first, l.second, l.third, v.celsius, v.tw, v.th, align, cur)
                }
                if (!bz.isNaN() && bs > 0.05f && bs > cs + 0.03f) {
                    recent.addLast(bz); while (recent.size > 5) recent.removeFirst()
                } else {
                    recent.addLast(cur); while (recent.size > 5) recent.removeFirst()
                }
                autoTarget = recent.sorted()[recent.size / 2]
            }
            delay(500)
        }
        autoTarget = Float.NaN
    }
    LaunchedEffect(autoTrack) {
        while (autoTrack) {
            val tgt = autoTarget
            if (!tgt.isNaN()) {
                val now = if (dist.isInfinite()) 1f / 5f else 1f / dist
                val goal = 1f / tgt
                val next = now + (goal - now) * 0.12f          // ~0.4 s time constant at 30 fps
                dist = (1f / next).coerceIn(0.3f, 5f)
            }
            delay(33)
        }
        store.distanceM = if (dist.isInfinite()) 1000f else dist
    }

    LaunchedEffect(tv.frameNs, depthOn, showHidden, align, dist, palette) {
        val c = tv.celsius; val st = tv.stats
        warped = if (depthOn && c != null && st != null && align.stereo == null)
            withContext(Dispatchers.Default) { warp.render(c, tv.tw, tv.th, st.lo, st.hi, palette, depthMap.get(), align, dist, showHidden).copy(android.graphics.Bitmap.Config.ARGB_8888, false) }
        else null
    }

    LaunchedEffect(depthVer, mode) {
        depthBmp = if (mode == ViewMode.DEPTH || mode == ViewMode.CAM_DEPTH) depthMap.get()?.let { withContext(Dispatchers.Default) { depthBitmap(it) } } else null
    }

    fun depthAt(p: Offset): Float? {
        val m = depthMap.get() ?: return null
        if (box.width == 0) return null
        val x = (p.x / box.width * m.w).toInt().coerceIn(0, m.w - 1)
        val y = (p.y / box.height * m.h).toInt().coerceIn(0, m.h - 1)
        return m.z[y * m.w + x]
    }

    /** Thermal-only view: the raw thermal image fitted to the viewport (no alignment, warp, gaps or hatching). */
    fun rawFitMatrix(): Matrix? {
        val b = tv.bitmap ?: return null
        if (box.width == 0) return null
        val sc = minOf(box.width.toFloat() / b.width, box.height.toFloat() / b.height)
        return Matrix().apply { postScale(sc, sc); postTranslate((box.width - b.width * sc) / 2f, (box.height - b.height * sc) / 2f) }
    }
    /** Thermal-pixel → screen mapping for the current mode (raw fit in Thermal mode, aligned otherwise). */
    fun screenMatrix(w: Float, h: Float): Matrix =
        if (mode == ViewMode.THERMAL && tv.bitmap != null) rawFitMatrix()!!.apply { preScale(tv.bitmap!!.width.toFloat() / tv.tw, tv.bitmap!!.height.toFloat() / tv.th) }
        else align.matrix(w, h, tv.tw, tv.th, dist)

    fun thermalMatrix(): Matrix? {
        val b = tv.bitmap ?: return null
        if (box.width == 0) return null
        return align.matrix(box.width.toFloat(), box.height.toFloat(), tv.tw, tv.th, dist).apply {
            preScale(tv.tw.toFloat() / b.width, tv.th.toFloat() / b.height)
        }
    }

    fun spotTemp(p: Offset): Float? {
        val c = tv.celsius ?: return null
        val m = screenMatrix(box.width.toFloat(), box.height.toFloat())
        val inv = Matrix(); if (!m.invert(inv)) return null
        val pts = floatArrayOf(p.x, p.y); inv.mapPoints(pts)
        val x = pts[0].toInt(); val y = pts[1].toInt()
        return if (x in 0 until tv.tw && y in 0 until tv.th) c[y * tv.tw + x] else null
    }

    fun takePhoto() {
        val v = thermal.view.value
        val bmp = v.bitmap ?: run { Toast.makeText(ctx, "No thermal image yet", Toast.LENGTH_SHORT).show(); return }
        val snapAlign = align; val snapDist = dist; val snapOpacity = opacity
        imageCapture.takePicture(exec, object : ImageCapture.OnImageCapturedCallback() {
            override fun onCaptureSuccess(image: ImageProxy) {
                val rot = image.imageInfo.rotationDegrees
                val buf = image.planes[0].buffer; val jpeg = ByteArray(buf.remaining()).also { buf.get(it) }
                image.close()
                try {
                    val ts = MediaSaver.stamp()
                    MediaSaver.newPicture(ctx, "${ts}_rgb.jpg", "image/jpeg").second.use { it.write(jpeg) }
                    MediaSaver.saveBitmap(ctx, "${ts}_thermal.png", bmp, png = true)
                    val fused = MediaSaver.fuse(jpeg, rot, bmp, v.tw, v.th, snapAlign, snapDist, snapOpacity)
                    MediaSaver.saveBitmap(ctx, "${ts}_fused.jpg", fused, png = false)
                    // separate channels: aligned thermal (transparent where hidden/outside), hidden mask, depth
                    val dm = depthMap.get(); val st = v.stats; val cc = v.celsius
                    if (dm != null && st != null && cc != null && snapAlign.stereo == null) {
                        val wp = DepthWarp()
                        val aligned = wp.render(cc, v.tw, v.th, st.lo, st.hi, thermal.palette, dm, snapAlign, snapDist, false)
                        MediaSaver.saveBitmap(ctx, "${ts}_thermal_aligned.png", aligned, png = true)
                        val mask = android.graphics.Bitmap.createBitmap(IntArray(wp.outW * wp.outH) { if (wp.hiddenMask[it].toInt() != 0) -1 else 0xFF000000.toInt() }, wp.outW, wp.outH, android.graphics.Bitmap.Config.ARGB_8888)
                        MediaSaver.saveBitmap(ctx, "${ts}_hidden_mask.png", mask, png = true)
                    }
                    if (dm != null) {
                        MediaSaver.saveBitmap(ctx, "${ts}_depth_vis.png", depthBitmap(dm), png = true)
                        MediaSaver.newRaw(ctx, "${ts}_depth_m_${dm.w}x${dm.h}.f32").second.use { os ->
                            val bb = java.nio.ByteBuffer.allocate(dm.z.size * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN); dm.z.forEach { bb.putFloat(it) }; os.write(bb.array())
                        }
                    }
                    v.celsius?.let { c ->
                        val meta = JSONObject().put("alignment", snapAlign.toJson()).put("distance_m", if (snapDist.isInfinite()) -1 else snapDist)
                            .put("oriented", true).put("calibrated", v.calibrated).put("rgb_rotation", rot)
                        ThermalStreamWriter(MediaSaver.newRaw(ctx, "${ts}_thermal.tfr").second, v.tw, v.th, meta).use { it.write(v.frameNs, c) }
                    }
                    toast(ctx, "Saved to Pictures/${MediaSaver.DIR}")
                } catch (e: Exception) { toast(ctx, "Save failed: ${e.message}") }
            }
            override fun onError(e: ImageCaptureException) = toast(ctx, "Photo failed: ${e.message}")
        })
    }

    /**
     * Dataset pair: full-res phone photo + the calibrated thermal frame captured nearest in time.
     * Saved to Pictures/ThermalFusion/pairs/<session>/<n>_rgb.jpg and <n>_thermal.tfr (+ JSON inside the .tfr).
     * Camera sensor timestamps use the boot-time clock; thermal frames use System.nanoTime → convert.
     */
    val session = remember { MediaSaver.stamp() }
    fun capturePair() {
        val snapAlign = align; val snapDist = dist
        imageCapture.takePicture(exec, object : ImageCapture.OnImageCapturedCallback() {
            override fun onCaptureSuccess(image: ImageProxy) {
                val sensorNs = image.imageInfo.timestamp
                val bootToMono = android.os.SystemClock.elapsedRealtimeNanos() - System.nanoTime()
                val monoNs = sensorNs - bootToMono
                val rot = image.imageInfo.rotationDegrees
                val buf = image.planes[0].buffer; val jpeg = ByteArray(buf.remaining()).also { buf.get(it) }
                image.close()
                val f = thermal.closestFrame(monoNs) ?: return toast(ctx, "No thermal frame")
                try {
                    val n = "%04d".format(pairCount)
                    val dir = "pairs/$session"
                    MediaSaver.newRaw(ctx, "${n}_rgb.jpg", dir, "image/jpeg").second.use { it.write(jpeg) }
                    val meta = JSONObject().put("alignment", snapAlign.toJson()).put("distance_m", if (snapDist.isInfinite()) -1 else snapDist)
                        .put("oriented", false).put("calibrated", f.calibrated).put("rgb_rotation", rot)
                        .put("rgb_sensor_ts_boottime_ns", sensorNs).put("thermal_ts_mono_ns", f.timestampNs)
                        .put("sync_error_ms", (f.timestampNs - monoNs) / 1e6)
                        .put("phone", android.os.Build.MODEL)
                        .put("camera_calibration", camInfo?.toJson() ?: JSONObject())
                    ThermalStreamWriter(MediaSaver.newRaw(ctx, "${n}_thermal.tfr", dir).second, 256, 192, meta).use { it.write(f.timestampNs, f.celsius) }
                    depthMap.get()?.let { dm ->
                        MediaSaver.newRaw(ctx, "${n}_depth_m_${dm.w}x${dm.h}.f32", dir).second.use { os ->
                            val bb = java.nio.ByteBuffer.allocate(dm.z.size * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN); dm.z.forEach { bb.putFloat(it) }; os.write(bb.array())
                        }
                    }
                    pairCount++
                } catch (e: Exception) { toast(ctx, "Pair save failed: ${e.message}") }
            }
            override fun onError(e: ImageCaptureException) = toast(ctx, "Pair photo failed: ${e.message}")
        })
    }
    LaunchedEffect(pairMode) {
        while (pairMode) { capturePair(); delay((pairInterval * 1000).toLong()) }
    }

    fun toggleRecord() {
        recording?.let { it.stop(); recording = null; thermal.rawListener.set(null); return }
        val ts = MediaSaver.stamp()
        val writer = try {
            val meta = JSONObject().put("alignment", align.toJson()).put("distance_m", if (dist.isInfinite()) -1 else dist).put("oriented", false)
                .put("note", "frames are the camera's native 256x192 orientation; apply alignment.quarterTurns/mirror")
            ThermalStreamWriter(MediaSaver.newRaw(ctx, "${ts}_thermal.tfr").second, 256, 192, meta)
        } catch (e: Exception) { toast(ctx, "Cannot create thermal file: ${e.message}"); return }
        thermal.rawListener.set { f -> runCatching { writer.write(f.timestampNs, f.celsius) } }
        val cv = android.content.ContentValues().apply {
            put(android.provider.MediaStore.MediaColumns.DISPLAY_NAME, "${ts}_rgb.mp4")
            put(android.provider.MediaStore.MediaColumns.RELATIVE_PATH, "${android.os.Environment.DIRECTORY_MOVIES}/${MediaSaver.DIR}")
        }
        val opts = MediaStoreOutputOptions.Builder(ctx.contentResolver, android.provider.MediaStore.Video.Media.EXTERNAL_CONTENT_URI).setContentValues(cv).build()
        var pending = videoCapture.output.prepareRecording(ctx, opts)
        if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) pending = pending.withAudioEnabled()
        recording = pending.start(ContextCompat.getMainExecutor(ctx)) { ev ->
            if (ev is VideoRecordEvent.Finalize) {
                thermal.rawListener.set(null); runCatching { writer.close() }
                toast(ctx, if (ev.hasError()) "Video error ${ev.error}" else "Saved video (Movies/${MediaSaver.DIR}) + ${writer.frames} thermal frames (Documents/${MediaSaver.DIR})")
            }
        }
    }

    Column(Modifier.fillMaxSize().background(Color.Black).safeDrawingPadding()) {
        // ---- status bar ----
        Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 6.dp), verticalAlignment = UiAlign.CenterVertically) {
            val st = tv.stats
            Text(
                if (st != null) "max %.1f°  min %.1f°  centre %.1f°".format(st.max, st.min, st.center) else status,
                color = Color.White, fontSize = 14.sp, modifier = Modifier.weight(1f),
            )
            if (tv.bitmap != null) Text("%.0f fps".format(tv.fps), color = Color.Gray, fontSize = 12.sp)
            else TextButton({ thermal.reconnect() }) { Text("Connect") }
            IconButton(onClick = { showSettings = true }) { Icon(Icons.Default.Settings, "Settings", tint = Color.White) }
        }

        // ---- 3:4 viewport: camera + aligned thermal ----
        Box(
            Modifier.fillMaxWidth().aspectRatio(3f / 4f).onSizeChanged { box = it }
                .pointerInput(calibrating) {
                    if (calibrating) detectTransformGestures { centroid, pan, zoom, rot ->
                        val w = box.width.toFloat(); val h = box.height.toFloat()
                        // pan/zoom/rotate about the current overlay centre; parallax term is kept, so the
                        // infinity pose shifts by the same amount and calibration holds at all distances.
                        align = align.copy(cx = align.cx + pan.x / w, cy = align.cy + pan.y / h,
                            widthFrac = (align.widthFrac * zoom).coerceIn(0.2f, 3f), rotationDeg = align.rotationDeg + rot)
                    }
                }
                .pointerInput(calibrating) { if (!calibrating) detectTapGestures { spot = if (spot == null) it else null } },
        ) {
            if (mode != ViewMode.THERMAL && mode != ViewMode.DEPTH) AndroidView({ previewView }, Modifier.fillMaxSize())
            Canvas(Modifier.fillMaxSize()) {
                val m = thermalMatrix()
                val b = tv.bitmap
                val db = depthBmp
                val depthMode = mode == ViewMode.DEPTH || mode == ViewMode.CAM_DEPTH
                if (depthMode && db != null) drawIntoCanvas { c ->
                    val p = android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG)
                    p.alpha = if (mode == ViewMode.DEPTH) 255 else (opacity * 255).toInt()
                    c.nativeCanvas.drawBitmap(db, null, android.graphics.RectF(0f, 0f, size.width, size.height), p)
                }
                val wb = warped
                if (depthMode) { /* depth views: no thermal layer */ }
                else if (mode == ViewMode.THERMAL) { val rm = rawFitMatrix(); val rb = tv.bitmap
                    if (rm != null && rb != null) drawIntoCanvas { it.nativeCanvas.drawBitmap(rb, rm, android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG)) } }
                else if (mode != ViewMode.CAMERA && wb != null) drawIntoCanvas { c ->
                    val p = android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG)
                    p.alpha = if (mode == ViewMode.THERMAL) 255 else (opacity * 255).toInt()
                    c.nativeCanvas.drawBitmap(wb, null, android.graphics.RectF(0f, 0f, size.width, size.height), p)
                } else if (mode != ViewMode.CAMERA && !depthMode && m != null && b != null) drawIntoCanvas { c ->
                    val p = android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG)
                    p.alpha = if (mode == ViewMode.THERMAL) 255 else (opacity * 255).toInt()
                    c.nativeCanvas.drawBitmap(b, m, p)
                }
                // hottest / coldest markers
                val st = tv.stats
                if (st != null && box.width > 0) {
                    val am = screenMatrix(size.width, size.height)
                    fun mark(idx: Int, col: Color, t: Float) {
                        val pt = floatArrayOf(idx % tv.tw + 0.5f, idx / tv.tw + 0.5f); am.mapPoints(pt)
                        drawCircle(col, 12f, Offset(pt[0], pt[1]), style = androidx.compose.ui.graphics.drawscope.Stroke(4f))
                        drawIntoCanvas { it.nativeCanvas.drawText("%.1f°".format(t), pt[0] + 16, pt[1] - 12, android.graphics.Paint().apply { color = android.graphics.Color.WHITE; textSize = 36f; setShadowLayer(4f, 0f, 0f, android.graphics.Color.BLACK) }) }
                    }
                    mark(st.maxIdx, Color.Red, st.max)
                    mark(st.minIdx, Color.Cyan, st.min)
                }
                spot?.let { s ->
                    drawCircle(Color.Green, 14f, s, style = androidx.compose.ui.graphics.drawscope.Stroke(4f))
                    val dm = mode == ViewMode.DEPTH || mode == ViewMode.CAM_DEPTH
                    if (dm) depthAt(s)?.let { z -> drawIntoCanvas { it.nativeCanvas.drawText("%.2f m".format(z), s.x + 18, s.y - 14, android.graphics.Paint().apply { color = android.graphics.Color.WHITE; textSize = 40f; setShadowLayer(4f, 0f, 0f, android.graphics.Color.BLACK) }) } }
                    else spotTemp(s)?.let { t -> drawIntoCanvas { it.nativeCanvas.drawText("%.1f°".format(t), s.x + 18, s.y - 14, android.graphics.Paint().apply { color = android.graphics.Color.GREEN; textSize = 40f; setShadowLayer(4f, 0f, 0f, android.graphics.Color.BLACK) }) } }
                }
            }
            if ((mode == ViewMode.DEPTH || mode == ViewMode.CAM_DEPTH) && depthBmp == null) Text(
                if (!depthOn) "Turn on the Depth chip to see the depth map" else "Depth model: $depthStatus",
                color = Color.White, fontSize = 13.sp, modifier = Modifier.align(UiAlign.Center).background(Color(0x99000000)).padding(8.dp),
            )
            if (mode == ViewMode.DEPTH || mode == ViewMode.CAM_DEPTH) Text(
                "near 0.3 m ◀ red · yellow · green · blue ▶ far 6 m   (tap = distance)",
                color = Color.White, fontSize = 11.sp, modifier = Modifier.align(UiAlign.BottomCenter).background(Color(0x99000000)).padding(4.dp),
            )
            if (calibrating) Text(
                if (align.stereo != null) "Stereo calibration active — only distance changes the overlay. Remove it in Settings to align by hand."
                else "ALIGN: point at a warm object ${fmtDist(dist)} away. Drag / pinch / twist the thermal layer until edges match.",
                color = Color.Yellow, fontSize = 13.sp, modifier = Modifier.align(UiAlign.TopCenter).background(Color(0x99000000)).padding(8.dp),
            )
        }

        // ---- controls ----
        Column(Modifier.fillMaxWidth().weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 12.dp)) {
            Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                ViewMode.entries.forEach { m -> FilterChip(mode == m, { mode = m }, { Text(m.label) }) }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Palette.entries.take(4).forEach { p -> FilterChip(palette == p, { palette = p }, { Text(p.label, fontSize = 12.sp) }) }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Palette.entries.drop(4).forEach { p -> FilterChip(palette == p, { palette = p }, { Text(p.label, fontSize = 12.sp) }) }
                FilterChip(thermal.renderer.scale >= 4, {
                    thermal.renderer.scale = if (thermal.renderer.scale >= 4) 2 else 4
                }, { Text("HD upscale", fontSize = 12.sp) })
            }
            if (mode == ViewMode.FUSION || mode == ViewMode.CAM_DEPTH) {
                Text("Thermal opacity ${(opacity * 100).roundToInt()}%", color = Color.White, fontSize = 13.sp)
                Slider(opacity, { opacity = it })
            }
            Row(verticalAlignment = UiAlign.CenterVertically) {
                Text("Distance ${fmtDist(dist)}", color = Color.White, fontSize = 13.sp, modifier = Modifier.width(120.dp))
                FilterChip(autoTrack, { autoTrack = !autoTrack }, { Text("Auto") })
                Spacer(Modifier.width(6.dp))
                FilterChip(depthOn, { depthOn = !depthOn; prefs.edit().putBoolean("depth", depthOn).apply() }, {
                    Text(when {
                        !depthOn -> "Depth"
                        depthStatus == "downloading" -> "Depth ${(depthProgress * 100).roundToInt()}%"
                        depthStatus == "ready" -> "Depth ✓"
                        depthStatus.startsWith("error") -> "Depth ✗"
                        else -> "Depth…"
                    })
                })
                Spacer(Modifier.width(6.dp))
                OutlinedButton(onClick = {
                    val l = luma.get(); val v = thermal.view.value
                    if (l != null && v.celsius != null) {
                        val (z, s) = AutoAlign.bestDistance(l.first, l.second, l.third, v.celsius, v.tw, v.th, align)
                        if (!z.isNaN()) { dist = z; toast(ctx, "Matched at ${fmtDist(z)} (score %.2f)".format(s)) }
                    }
                }) { Text("Match once") }
            }
            Slider(distToSlider(dist), { dist = sliderToDist(it); store.distanceM = if (dist.isInfinite()) 1000f else dist }, enabled = !autoTrack)
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = UiAlign.CenterVertically) {
                FilterChip(calibrating, { if (calibrating) store.save(align); calibrating = !calibrating }, { Text(if (calibrating) "Save alignment" else "Align") })
                if (calibrating) {
                    TextButton({ align = align.copy(quarterTurns = (align.quarterTurns + 1) % 4) }) { Text("Rotate 90°") }
                    TextButton({ align = align.copy(mirror = !align.mirror) }) { Text("Mirror") }
                    TextButton({ align = store.reset() }) { Text("Reset") }
                }
            }
            Row(verticalAlignment = UiAlign.CenterVertically) {
                FilterChip(pairMode, { pairMode = !pairMode }, { Text(if (pairMode) "Exporting pairs ($pairCount)" else "Export pairs") })
                Spacer(Modifier.width(8.dp))
                Text("every %.0f s".format(pairInterval), color = Color.White, fontSize = 13.sp)
            }
            if (pairMode) Slider(pairInterval, { pairInterval = it }, valueRange = 1f..10f, steps = 8)
            Spacer(Modifier.height(8.dp))
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceEvenly) {
                FilledIconButton(onClick = ::takePhoto, modifier = Modifier.width(72.dp).height(56.dp)) { Icon(Icons.Default.CameraAlt, "Photo") }
                FilledIconButton(onClick = ::toggleRecord, modifier = Modifier.width(72.dp).height(56.dp)) {
                    Icon(if (recording != null) Icons.Default.Stop else Icons.Default.FiberManualRecord, "Record", tint = if (recording != null) Color.White else Color.Red)
                }
            }
            Spacer(Modifier.height(16.dp))
        }
    }

    var tick by remember { mutableStateOf(0) }
    LaunchedEffect(showSettings) { while (showSettings) { delay(500); tick++ } }
    if (showSettings) AlertDialog(
        onDismissRequest = { showSettings = false },
        confirmButton = { TextButton({ showSettings = false }) { Text("Close") } },
        title = { Text("Thermal Fusion") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Phone: ${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}")
                Text("Alignment is saved per phone model. Status: $status")
                val sc = align.stereo
                Text(if (sc != null) "Stereo calibration: baseline %.0f mm, RMS %.2f px".format(sc.baselineMm, sc.rmsPx)
                     else "No stereo calibration (using manual alignment). Make one with tools/calibrate_stereo.py.")
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton({ importCal.launch(arrayOf("application/json", "text/plain", "*/*")) }) { Text("Import calibration.json") }
                    if (sc != null) TextButton({ align = store.clearStereo() }) { Text("Remove") }
                }
                Row(verticalAlignment = UiAlign.CenterVertically) {
                    androidx.compose.material3.Switch(showHidden, { showHidden = it; prefs.edit().putBoolean("showHidden", it).apply() })
                    Spacer(Modifier.width(8.dp))
                    Text("Show areas hidden from the thermal camera (hatched)")
                }
                @Suppress("UNUSED_EXPRESSION") tick
                Text("Depth model: $depthStatus" + (if (depthStatus == "ready") " · ${depthEst.backend} · ${depthEst.lastMs} ms/frame (metre-scale refresh ${depthEst.anchorMs} ms every 6 s)" else "") +
                     (if (depthStatus == "ready") " · hidden ${(warp.hiddenFraction * 100).roundToInt()}%" else ""))
                if (depthEst.switching.isNotEmpty()) Text("Switching in the background (current depth keeps running): ${depthEst.switching}", fontSize = 12.sp)
                if (depthEst.startMs > 0) Text("Depth now ${depthEst.lastMs} ms vs ${depthEst.startMs} ms at start" +
                    (if (depthEst.lastMs > depthEst.startMs * 1.5) " — slowing (phone heating up?) → lower resolution or rate" else ""), fontSize = 12.sp)
                Text("Depth resolution (higher = sharper, slower):", fontSize = 13.sp)
                Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    DepthEstimator.RESOLUTIONS.forEach { r -> FilterChip(depthRes == r, { depthRes = r; prefs.edit().putString("depthRes", r.tag).apply() }, { Text(r.label, fontSize = 12.sp) }) }
                }
                Row(verticalAlignment = UiAlign.CenterVertically) {
                    androidx.compose.material3.Switch(gpuFp16, { gpuFp16 = it; prefs.edit().putBoolean("gpuFp16", it).apply() })
                    Spacer(Modifier.width(8.dp))
                    Text("Fast GPU maths (fp16) — quicker but lower-quality depth", fontSize = 13.sp)
                }
                Text("Depth updates per second (lower = cooler phone):", fontSize = 13.sp)
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    listOf(3, 5, 10, 15, 25).forEach { f -> FilterChip(depthFps == f, { depthFps = f; prefs.edit().putInt("depthFps", f).apply() }, { Text("$f", fontSize = 12.sp) }) }
                }
                if (depthEst.backendErrors.isNotEmpty()) Text("Accelerators unavailable: ${depthEst.backendErrors}", fontSize = 11.sp)
                Text(camInfo?.let { ci ->
                    if (ci.valid) "Phone camera ${ci.cameraId}: factory calibration fx %.0f fy %.0f cx %.0f cy %.0f (active %dx%d)%s".format(
                        ci.intrinsics!![0], ci.intrinsics[1], ci.intrinsics[2], ci.intrinsics[3], ci.activeW, ci.activeH,
                        ci.distortion?.let { d -> ", distortion k1 %.3f".format(d[0]) } ?: "")
                    else "Phone camera ${ci.cameraId}: no factory calibration reported (focal ${ci.focalMm} mm)"
                } ?: "Phone camera: unavailable", fontSize = 12.sp)
                UpdateCard(always = true)
            }
        },
    )
}

private fun toast(ctx: android.content.Context, msg: String) =
    ContextCompat.getMainExecutor(ctx).execute { Toast.makeText(ctx, msg, Toast.LENGTH_LONG).show() }

/** Analysis frame (RGBA) as an upright portrait bitmap, ≤ 640 px on the long side. */
private fun uprightBitmap(img: ImageProxy): android.graphics.Bitmap {
    val src = img.toBitmap()
    val rot = img.imageInfo.rotationDegrees.toFloat()
    val s = 640f / maxOf(src.width, src.height)
    val m = Matrix().apply { postScale(s, s); postRotate(rot) }
    return android.graphics.Bitmap.createBitmap(src, 0, 0, src.width, src.height, m, true)
}

/** Downsampled luminance (≤ 240 px on the short side) for edge matching. */
private fun lumaOf(b: android.graphics.Bitmap): Triple<ByteArray, Int, Int> {
    val step = maxOf(1, minOf(b.width, b.height) / 240)
    val w = b.width / step; val h = b.height / step
    val px = IntArray(b.width * b.height); b.getPixels(px, 0, b.width, 0, 0, b.width, b.height)
    val out = ByteArray(w * h)
    for (y in 0 until h) for (x in 0 until w) {
        val p = px[y * step * b.width + x * step]
        out[y * w + x] = ((((p shr 16) and 0xFF) * 77 + ((p shr 8) and 0xFF) * 150 + (p and 0xFF) * 29) shr 8).toByte()
    }
    return Triple(out, w, h)
}

/** Y plane of an analysis frame, rotated upright (portrait) and downsampled to ≤ 320 px wide. */
private fun portraitLuma(img: ImageProxy): Triple<ByteArray, Int, Int> {
    val p = img.planes[0]; val buf = p.buffer; val rs = p.rowStride
    val w = img.width; val h = img.height; val rot = img.imageInfo.rotationDegrees
    val step = maxOf(1, minOf(w, h) / 240)
    val sw = w / step; val sh = h / step
    val src = ByteArray(sw * sh)
    for (y in 0 until sh) for (x in 0 until sw) src[y * sw + x] = buf.get(y * step * rs + x * step)
    return when (rot) {
        90 -> Triple(ByteArray(sw * sh).also { d -> for (y in 0 until sh) for (x in 0 until sw) d[x * sh + (sh - 1 - y)] = src[y * sw + x] }, sh, sw)
        270 -> Triple(ByteArray(sw * sh).also { d -> for (y in 0 until sh) for (x in 0 until sw) d[(sw - 1 - x) * sh + y] = src[y * sw + x] }, sh, sw)
        180 -> Triple(src.reversedArray(), sw, sh)
        else -> Triple(src, sw, sh)
    }
}
