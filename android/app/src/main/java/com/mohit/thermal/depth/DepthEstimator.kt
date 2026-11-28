package com.mohit.thermal.depth

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import kotlinx.coroutines.flow.MutableStateFlow
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicReference
import kotlin.concurrent.thread

/** Metric depth map: metres, row-major, [h] rows x [w] cols, covering the whole (portrait 3:4) camera frame. */
class DepthMap(val z: FloatArray, val w: Int, val h: Int)

/**
 * Hybrid on-device depth:
 *  • ZipDepth (6.1M-param CNN, MIT, github.com/fabiotosi92/ZipDepth) on every depth frame at a user-selectable
 *    resolution — GPU (LiteRT GPU delegate, fp16 TFLite; OpenCL then OpenGL, compile cache) → LiteRT CPU (XNNPACK)
 *    → ONNX CPU — producing relative inverse depth.
 *  • Depth-Anything-V2 Metric-Indoor-Small every [ANCHOR_MS] in the background (210x280) → refits 1/Z = a·d + b.
 *
 * Each resolution runs in its own [Engine] on its own thread (the GPU delegate is bound to the thread that created
 * it). Switching resolution builds the new engine in the BACKGROUND — the current one keeps producing depth until the
 * new one is ready — so a slow first-time GPU kernel compile never blanks the overlay. GPU results are remembered per
 * (backend, resolution): a timeout at a large size never disables the GPU for smaller sizes.
 */
class DepthEstimator(private val ctx: Context) {
    data class Res(val w: Int, val h: Int) { val label get() = "${w}×${h}"; val tag get() = "${w}x${h}" }

    companion object {
        val RESOLUTIONS = listOf(Res(192, 256), Res(288, 384), Res(384, 512), Res(480, 640))
        private const val DA_W = 210
        private const val DA_H = 280
        private const val DA_SCALE = 0.676f
        private const val ANCHOR_MS = 6000L
        private const val GPU_COMPILE_LIMIT_MS = 300_000L      // background compile: generous, happens once (cached)
        private const val TAG = "Depth"
        private const val BASE = "https://github.com/MohitBurkule/thermal-fusion/releases/download/models-1/"
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
        private val GPU_BACKENDS = listOf("OPENCL", "OPENGL")
    }

    // ---------------- public state (read by the UI) ----------------
    val status = MutableStateFlow("missing")
    val progress = MutableStateFlow(0f)
    @Volatile var lastMs = 0L; private set
    @Volatile var backend = ""; private set
    @Volatile var backendErrors = ""; private set
    @Volatile var anchorMs = 0L; private set
    @Volatile var startMs = 0L; private set
    @Volatile var maxFps = 10
    /** GPU fp16 maths is faster but visibly degrades ZipDepth's output; default is full fp32 on the GPU. */
    @Volatile var gpuFp16 = false
    @Volatile var res: Res = RESOLUTIONS[1]; private set
    /** Non-empty while a new resolution is being prepared in the background. */
    @Volatile var switching = ""; private set
    @Volatile var onDepth: ((DepthMap) -> Unit)? = null

    // ---------------- shared ----------------
    private val prefs = ctx.getSharedPreferences("depth_gpu", Context.MODE_PRIVATE)
    private var env: OrtEnvironment? = null
    private var da: OrtSession? = null
    private val cpuThreads = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
    private val latest = AtomicReference<Bitmap?>(null)
    private val signal = Object()
    private val engines = ConcurrentHashMap<Res, Engine>()
    @Volatile private var active: Engine? = null
    @Volatile private var wanted: Res? = null

    // GPU knowledge, persisted: "ok:<backend>:<res>" / "fail:<backend>:<res>" → reason
    private fun gpuKey(kind: String, b: String, r: Res) = "$kind:$b:${r.tag}"
    private fun gpuOkAnywhere(b: String) = prefs.all.keys.any { it.startsWith("ok:$b:") }
    private fun gpuFailedHere(b: String, r: Res) = prefs.contains(gpuKey("fail", b, r))
    private fun gpuNotes() = prefs.all.filterKeys { it.startsWith("fail:") }.entries
        .joinToString("; ") { (k, v) -> "GPU ${k.removePrefix("fail:")}: $v" }

    @Volatile private var a = 7.81f
    @Volatile private var b = 0.215f
    @Volatile private var lastAnchor = 0L
    @Volatile private var anchorBusy = false
    private val daPx = IntArray(DA_W * DA_H); private val daIn = FloatArray(3 * DA_W * DA_H)
    private var daBmp: Bitmap? = null

    private fun files(r: Res) = File(ctx.filesDir, "zipdepth_${r.tag}_float16.tflite") to File(ctx.filesDir, "zipdepth_${r.tag}.onnx")
    private val daFile = File(ctx.filesDir, "da2_metric_210x280.onnx")

    /** Select a resolution: downloads if needed, then builds its engine in the background; the current one keeps running. */
    fun prepare(r: Res = res, force: Boolean = false) {
        wanted = r
        if (engines[r]?.building == true) return
        if (active?.r == r && !force) return
        if (force) engines.remove(r)
        thread(name = "depth-prepare-${r.tag}") {
            try {
                val (tfl, onnx) = files(r)
                listOf(tfl to "zipdepth_${r.tag}_float16.tflite", onnx to "zipdepth_${r.tag}.onnx", daFile to "da2_metric_210x280.onnx")
                    .forEachIndexed { i, (f, name) -> if (!(f.exists() && f.length() > 5_000_000)) download(BASE + name, f, i, 3) }
                listOf("depth_anything_v2.tflite", "da2_metric_280x378.onnx").forEach { File(ctx.filesDir, it).delete() }
                synchronized(this) {
                    if (env == null) env = OrtEnvironment.getEnvironment()
                    if (da == null) da = env!!.createSession(daFile.absolutePath, OrtSession.SessionOptions().apply {
                        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT); setIntraOpNumThreads(1) })
                }
                if (wanted != r) return@thread                      // user picked something else meanwhile
                Engine(r).also { engines[r] = it }.start()
                if (active == null) status.value = "loading"
            } catch (t: Throwable) {
                Log.e(TAG, "prepare failed", t); if (active == null) status.value = "error: ${t.message}"
            }
        }
    }

    /** Non-blocking: hand the newest camera frame to the depth engines (older pending frames are dropped). */
    fun submit(frame: Bitmap) { latest.set(frame); synchronized(signal) { signal.notifyAll() } }

    private fun download(url: String, dst: File, i: Int, n: Int) {
        if (active == null) status.value = "downloading" else switching = "downloading ${dst.name}"
        val tmp = File(ctx.filesDir, dst.name + ".tmp")
        val c = URL(url).openConnection() as HttpURLConnection
        c.instanceFollowRedirects = true; c.connectTimeout = 20000; c.readTimeout = 60000
        if (c.responseCode !in 200..299) throw IllegalStateException("HTTP ${c.responseCode} for ${dst.name}")
        val total = c.contentLengthLong
        c.inputStream.use { inp -> tmp.outputStream().use { out ->
            val buf = ByteArray(1 shl 16); var read = 0L
            while (true) {
                val k = inp.read(buf); if (k < 0) break
                out.write(buf, 0, k); read += k
                if (total > 0) progress.value = ((i + read.toFloat() / total) / n).coerceAtMost(0.99f)
            }
        } }
        if (tmp.length() < 5_000_000) { tmp.delete(); throw IllegalStateException("${dst.name} download incomplete") }
        tmp.renameTo(dst)
    }

    /** One resolution's model + buffers, living entirely on its own thread. */
    private inner class Engine(val r: Res) {
        @Volatile var building = true
        @Volatile var stopped = false
        private val plane = r.w * r.h
        private val px = IntArray(plane); private val chw = FloatArray(3 * plane); private val dBuf = FloatArray(plane)
        private val gIn = ByteBuffer.allocateDirect(plane * 3 * 4).order(ByteOrder.nativeOrder())
        private val gOut = ByteBuffer.allocateDirect(plane * 4).order(ByteOrder.nativeOrder())
        private val scaled = Bitmap.createBitmap(r.w, r.h, Bitmap.Config.ARGB_8888)
        private var tfl: org.tensorflow.lite.Interpreter? = null
        private var ort: OrtSession? = null
        var label = ""
        private var lastRun = 0L; private var frames = 0; private var sumMs = 0L
        @Volatile private var compileStart = 0L; @Volatile private var compileBackend = ""

        fun start() {
            thread(name = "depth-engine-${r.tag}") {
                try { build() } catch (t: Throwable) { Log.e(TAG, "engine ${r.tag} build failed", t); building = false; return@thread }
                building = false
                if (wanted != r) { close(); engines.remove(r); return@thread }
                val old = active
                active = this; res = r; switching = ""; backend = label; startMs = 0
                status.value = "ready"; backendErrors = gpuNotes()
                old?.stopped = true
                loop()
            }
            thread(name = "depth-watch-${r.tag}", isDaemon = true) {         // background-compile watchdog
                while (building) {
                    Thread.sleep(1000)
                    val st = compileStart
                    if (active != null && building) switching = "preparing ${r.label}: ${compileBackend.ifEmpty { "loading" }}" +
                        (if (st > 0) " (compiling GPU kernels, first time only… ${(System.currentTimeMillis() - st) / 1000}s)" else "")
                    if (st > 0 && System.currentTimeMillis() - st > GPU_COMPILE_LIMIT_MS) {
                        prefs.edit().putString(gpuKey("fail", compileBackend, r), "compile took >${GPU_COMPILE_LIMIT_MS / 60000} min").apply()
                        Log.w(TAG, "GPU $compileBackend ${r.tag} compile >limit; restarting engine without it")
                        stopped = true; building = false; engines.remove(r)
                        if (wanted == r) Engine(r).also { engines[r] = it }.start()   // retry: this backend now marked failed
                        return@thread
                    }
                }
            }
        }

        private fun build() {
            val (tf, onnx) = files(r)
            // GPU: backends known to work (anywhere) first; skip ones that failed at THIS resolution
            val order = GPU_BACKENDS.sortedByDescending { gpuOkAnywhere(it) }
            for (bk in order) {
                if (gpuFailedHere(bk, r)) continue
                try {
                    compileBackend = bk; compileStart = System.currentTimeMillis()
                    val cache = File(ctx.cacheDir, "gpu-cache").apply { mkdirs() }
                    val o = org.tensorflow.lite.gpu.GpuDelegateFactory.Options().apply {
                        setPrecisionLossAllowed(gpuFp16)
                        setInferencePreference(org.tensorflow.lite.gpu.GpuDelegateFactory.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED)
                        setForceBackend(org.tensorflow.lite.gpu.GpuDelegateFactory.Options.GpuBackend.valueOf(bk))
                        setSerializationParams(cache.absolutePath, "zipdepth-${r.tag}-$bk-${if (gpuFp16) "fp16" else "fp32"}")
                    }
                    val it = org.tensorflow.lite.Interpreter(tf, org.tensorflow.lite.Interpreter.Options().addDelegate(org.tensorflow.lite.gpu.GpuDelegate(o)))
                    gIn.rewind(); gOut.rewind(); it.run(gIn, gOut)
                    compileStart = 0
                    if (stopped) { it.close(); return }
                    prefs.edit().putString(gpuKey("ok", bk, r), "ok").remove(gpuKey("fail", bk, r)).apply()
                    tfl = it; label = "ZipDepth GPU ($bk, ${if (gpuFp16) "fp16" else "fp32"}) ${r.label} + DA2 anchor"; return
                } catch (t: Throwable) {
                    compileStart = 0
                    Log.w(TAG, "GPU $bk ${r.tag} failed", t)
                    prefs.edit().putString(gpuKey("fail", bk, r), (t.cause ?: t).message?.take(100) ?: t.toString()).apply()
                }
            }
            compileBackend = "CPU"
            try {
                tfl = org.tensorflow.lite.Interpreter(tf, org.tensorflow.lite.Interpreter.Options().apply { setNumThreads(cpuThreads); setUseXNNPACK(true) })
                    .also { gIn.rewind(); gOut.rewind(); it.run(gIn, gOut) }
                label = "ZipDepth LiteRT CPU×$cpuThreads (XNNPACK) ${r.label} + DA2 anchor"; return
            } catch (t: Throwable) { Log.w(TAG, "LiteRT CPU failed", t) }
            ort = env!!.createSession(onnx.absolutePath, OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT); setIntraOpNumThreads(cpuThreads) })
            label = "ZipDepth ONNX CPU×$cpuThreads ${r.label} + DA2 anchor"
        }

        private fun loop() {
            while (!stopped) {
                val f = latest.get()
                val now = System.currentTimeMillis()
                if (f == null || now - lastRun < 1000L / maxFps.coerceAtLeast(1)) {
                    synchronized(signal) { signal.wait(30) }; continue
                }
                latest.compareAndSet(f, null); lastRun = now
                try { run(f)?.let { if (!stopped) onDepth?.invoke(it) } }
                catch (t: Throwable) { Log.w(TAG, "depth frame failed", t); backendErrors = "depth: ${t.message?.take(80)}" }
            }
            close()
        }

        private fun run(frame: Bitmap): DepthMap? {
            val t0 = System.nanoTime()
            Canvas(scaled).drawBitmap(frame, null, Rect(0, 0, r.w, r.h), Paint(Paint.FILTER_BITMAP_FLAG))
            scaled.getPixels(px, 0, r.w, 0, 0, r.w, r.h)
            val it = tfl
            if (it != null) {
                gIn.rewind()
                for (p in px) { gIn.putFloat(((p shr 16) and 0xFF) / 255f); gIn.putFloat(((p shr 8) and 0xFF) / 255f); gIn.putFloat((p and 0xFF) / 255f) }
                gIn.rewind(); gOut.rewind(); it.run(gIn, gOut); gOut.rewind(); gOut.asFloatBuffer().get(dBuf)
            } else {
                val s = ort ?: return null
                for (i in 0 until plane) { val p = px[i]
                    chw[i] = ((p shr 16) and 0xFF) / 255f; chw[plane + i] = ((p shr 8) and 0xFF) / 255f; chw[2 * plane + i] = (p and 0xFF) / 255f }
                OnnxTensor.createTensor(env!!, FloatBuffer.wrap(chw), longArrayOf(1, 3, r.h.toLong(), r.w.toLong())).use { inp ->
                    s.run(mapOf("image" to inp)).use { out -> (out[0] as OnnxTensor).floatBuffer.get(dBuf) } }
            }
            val now = System.currentTimeMillis()
            if (!anchorBusy && now - lastAnchor > ANCHOR_MS) { anchorBusy = true; lastAnchor = now; anchor(frame, dBuf.copyOf(), r) }
            val aa = a; val bb = b
            val z = FloatArray(plane) { 1f / (aa * dBuf[it] + bb).coerceAtLeast(1f / 30f) }
            lastMs = (System.nanoTime() - t0) / 1_000_000
            if (frames < 20) { frames++; sumMs += lastMs; if (frames == 20) startMs = sumMs / 20 }
            return DepthMap(z, r.w, r.h)
        }

        fun close() { runCatching { tfl?.close() }; runCatching { ort?.close() }; tfl = null; ort = null }
    }

    private fun anchor(frame: Bitmap, d: FloatArray, r: Res) {
        val bmp = (daBmp ?: Bitmap.createBitmap(DA_W, DA_H, Bitmap.Config.ARGB_8888).also { daBmp = it })
        Canvas(bmp).drawBitmap(frame, null, Rect(0, 0, DA_W, DA_H), Paint(Paint.FILTER_BITMAP_FLAG))
        bmp.getPixels(daPx, 0, DA_W, 0, 0, DA_W, DA_H)
        thread(name = "depth-anchor", priority = Thread.MIN_PRIORITY) {
            try {
                val s = da ?: return@thread; val e = env ?: return@thread
                val t0 = System.nanoTime(); val pl = DA_W * DA_H
                for (i in 0 until pl) { val c = daPx[i]
                    daIn[i] = (((c shr 16) and 0xFF) / 255f - MEAN[0]) / STD[0]
                    daIn[pl + i] = (((c shr 8) and 0xFF) / 255f - MEAN[1]) / STD[1]
                    daIn[2 * pl + i] = ((c and 0xFF) / 255f - MEAN[2]) / STD[2] }
                val z = FloatArray(pl)
                OnnxTensor.createTensor(e, FloatBuffer.wrap(daIn), longArrayOf(1, 3, DA_H.toLong(), DA_W.toLong())).use { inp ->
                    s.run(mapOf("image" to inp)).use { out -> (out[0] as OnnxTensor).floatBuffer.get(z) } }
                var n = 0; var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0
                for (yy in 4 until DA_H - 4 step 4) for (xx in 4 until DA_W - 4 step 4) {
                    val zm = z[yy * DA_W + xx] * DA_SCALE; if (zm < 0.15f || zm > 30f) continue
                    val dz = d[(yy * r.h / DA_H) * r.w + (xx * r.w / DA_W)].toDouble(); val iy = 1.0 / zm
                    n++; sx += dz; sy += iy; sxx += dz * dz; sxy += dz * iy
                }
                val den = n * sxx - sx * sx
                if (n > 100 && den > 1e-12) {
                    val na = ((n * sxy - sx * sy) / den).toFloat(); val nb = ((sy - na * sx) / n).toFloat()
                    if (na > 0f) { a = 0.5f * a + 0.5f * na; b = 0.5f * b + 0.5f * nb }
                }
                anchorMs = (System.nanoTime() - t0) / 1_000_000
            } catch (t: Throwable) { Log.w(TAG, "anchor failed", t) } finally { anchorBusy = false }
        }
    }
}
