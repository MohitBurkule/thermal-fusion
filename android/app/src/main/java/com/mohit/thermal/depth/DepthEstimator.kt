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
import kotlin.concurrent.thread

/** Metric depth map: metres, row-major, [h] rows x [w] cols, covering the whole (portrait 3:4) camera frame. */
class DepthMap(val z: FloatArray, val w: Int, val h: Int)

/**
 * Hybrid on-device depth:
 *  • ZipDepth (6.1M-param CNN, MIT, github.com/fabiotosi92/ZipDepth) on every depth frame, at a user-selectable
 *    resolution, on the GPU (LiteRT GPU delegate, fp16 TFLite) with ONNX-Runtime CPU fallback → relative inverse depth.
 *  • Depth-Anything-V2 Metric-Indoor-Small every [ANCHOR_MS] in the background (210x280) → refits 1/Z = a·d + b.
 *    It runs on 1 thread at low priority so it never competes with the per-frame model.
 * Rate-limited to [maxFps] so the SoC doesn't heat up and throttle; buffers are reused (no per-frame garbage).
 */
class DepthEstimator(private val ctx: Context) {
    data class Res(val w: Int, val h: Int) { val label get() = "${w}×${h}"; val tag get() = "${w}x${h}" }

    companion object {
        val RESOLUTIONS = listOf(Res(192, 256), Res(288, 384), Res(384, 512), Res(480, 640))
        private const val DA_W = 210
        private const val DA_H = 280
        private const val DA_SCALE = 0.676f
        private const val ANCHOR_MS = 6000L        // metric-scale refresh (DA2 is heavy; scene scale changes slowly)
        private const val TAG = "Depth"
        private const val BASE = "https://github.com/MohitBurkule/thermal-fusion/releases/download/models-1/"
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
    }

    val status = MutableStateFlow("missing")
    val progress = MutableStateFlow(0f)
    @Volatile var lastMs = 0L; private set
    @Volatile var backend = ""; private set
    @Volatile var backendErrors = ""; private set
    @Volatile var anchorMs = 0L; private set
    /** Average ms of the first 20 frames after (re)loading; lets Settings show throttling ("now X vs start Y"). */
    @Volatile var startMs = 0L; private set
    @Volatile var maxFps = 10
    @Volatile var res: Res = RESOLUTIONS[1]; private set

    private var env: OrtEnvironment? = null
    private var cpu: OrtSession? = null
    private var da: OrtSession? = null
    private var gpu: org.tensorflow.lite.Interpreter? = null
    @Volatile private var gpuTried = false           // the GPU delegate must be created on the thread that runs it
    @Volatile private var loaded: Res? = null
    private var cpuThreads = 4

    // reusable buffers (reallocated only when the resolution changes)
    private var px = IntArray(0); private var chw = FloatArray(0); private var dBuf = FloatArray(0)
    private var gpuIn: ByteBuffer = ByteBuffer.allocateDirect(4); private var gpuOut: ByteBuffer = ByteBuffer.allocateDirect(4)
    private var scaled: Bitmap? = null
    private val daPx = IntArray(DA_W * DA_H); private val daIn = FloatArray(3 * DA_W * DA_H)
    private var daBmp: Bitmap? = null

    @Volatile private var a = 7.81f
    @Volatile private var b = 0.215f
    @Volatile private var lastAnchor = 0L
    @Volatile private var anchorBusy = false
    private var lastRun = 0L
    private var frames = 0; private var sumMs = 0L

    private fun files(r: Res) = File(ctx.filesDir, "zipdepth_${r.tag}_float16.tflite") to File(ctx.filesDir, "zipdepth_${r.tag}.onnx")
    private val daFile = File(ctx.filesDir, "da2_metric_210x280.onnx")

    /** Load (downloading if needed) the given resolution; safe to call again to switch. */
    fun prepare(r: Res = res) {
        if (status.value == "downloading" || status.value == "loading") return
        if (loaded == r && cpu != null) return
        res = r
        thread(name = "depth-prepare") {
            try {
                val (tfl, onnx) = files(r)
                listOf(tfl to "zipdepth_${r.tag}_float16.tflite", onnx to "zipdepth_${r.tag}.onnx", daFile to "da2_metric_210x280.onnx")
                    .forEachIndexed { i, (f, name) -> if (!(f.exists() && f.length() > 5_000_000)) download(BASE + name, f, i, 3) }
                listOf("depth_anything_v2.tflite", "da2_metric_280x378.onnx").forEach { File(ctx.filesDir, it).delete() }
                status.value = "loading"
                val e = OrtEnvironment.getEnvironment()
                val n = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
                fun opts(t: Int) = OrtSession.SessionOptions().apply { setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT); setIntraOpNumThreads(t) }
                env = e; cpuThreads = n
                synchronized(this) {
                    cpu?.close(); cpu = e.createSession(onnx.absolutePath, opts(n))
                    if (da == null) da = e.createSession(daFile.absolutePath, opts(1))
                    val plane = r.w * r.h
                    px = IntArray(plane); chw = FloatArray(3 * plane); dBuf = FloatArray(plane)
                    gpuIn = ByteBuffer.allocateDirect(plane * 3 * 4).order(ByteOrder.nativeOrder())
                    gpuOut = ByteBuffer.allocateDirect(plane * 4).order(ByteOrder.nativeOrder())
                    scaled = Bitmap.createBitmap(r.w, r.h, Bitmap.Config.ARGB_8888)
                    gpuTried = false                                 // (re)create the GPU interpreter on the camera thread
                    frames = 0; sumMs = 0; startMs = 0
                    loaded = r
                }
                backend = "ZipDepth CPU×$n + DA2 anchor"
                status.value = "ready"
            } catch (t: Throwable) {
                Log.e(TAG, "prepare failed", t); status.value = "error: ${t.message}"
            }
        }
    }

    /**
     * ZipDepth via LiteRT: GPU delegate first — WITHOUT the CompatibilityList allow-list, which doesn't know the
     * Tensor G5 PowerVR GPU yet — then LiteRT CPU with XNNPACK (much faster than ONNX Runtime for this CNN).
     */
    private fun tryGpu(r: Res): org.tensorflow.lite.Interpreter? {
        gpu?.close(); gpu = null
        val errs = mutableListOf<String>()
        if (!gpuDisabled) for (backendName in listOf("OPENCL", "OPENGL")) {
            if (gpuFailed.containsKey(backendName)) continue
            try {
                gpuStage = backendName
                val cache = File(ctx.cacheDir, "gpu-cache").apply { mkdirs() }
                val o = org.tensorflow.lite.gpu.GpuDelegateFactory.Options().apply {
                    setPrecisionLossAllowed(true)
                    setInferencePreference(org.tensorflow.lite.gpu.GpuDelegateFactory.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED)
                    setForceBackend(org.tensorflow.lite.gpu.GpuDelegateFactory.Options.GpuBackend.valueOf(backendName))
                    setSerializationParams(cache.absolutePath, "zipdepth-${r.tag}-$backendName")   // compile once, reuse
                }
                val it = org.tensorflow.lite.Interpreter(files(r).first, org.tensorflow.lite.Interpreter.Options().addDelegate(org.tensorflow.lite.gpu.GpuDelegate(o)))
                gpuIn.rewind(); gpuOut.rewind(); it.run(gpuIn, gpuOut)
                usedGpu = true; gpuBackend = backendName; backendErrors = gpuFailNote(); return it
            } catch (t: Throwable) {
                Log.w(TAG, "GPU $backendName failed", t); gpuFailed[backendName] = (t.cause ?: t).message?.take(100) ?: t.toString()
            }
        }
        errs += gpuFailNote()
        try {
            val it = org.tensorflow.lite.Interpreter(files(r).first, org.tensorflow.lite.Interpreter.Options().apply { setNumThreads(cpuThreads); setUseXNNPACK(true) })
            gpuIn.rewind(); gpuOut.rewind(); it.run(gpuIn, gpuOut)
            usedGpu = false; backendErrors = errs.joinToString("; "); return it
        } catch (t: Throwable) { errs += "LiteRT CPU: ${(t.cause ?: t).message?.take(80)}" }
        backendErrors = errs.joinToString("; "); return null
    }
    @Volatile private var usedGpu = false
    @Volatile var gpuBackend = ""; private set
    @Volatile private var gpuStage = ""
    /** Remembered GPU failures (backend → reason) so a later reload doesn't hide them. */
    private val gpuFailed = java.util.concurrent.ConcurrentHashMap<String, String>()
    private fun gpuFailNote() = gpuFailed.entries.joinToString("; ") { "GPU ${it.key}: ${it.value}" }

    // ---- dedicated worker: the camera thread never waits on depth; a watchdog rescues a hung GPU setup ----
    /** Called on the worker thread with each new depth map. */
    @Volatile var onDepth: ((DepthMap) -> Unit)? = null
    private val latest = java.util.concurrent.atomic.AtomicReference<Bitmap?>(null)
    private val signal = Object()
    @Volatile private var generation = 0
    @Volatile private var gpuInitStart = 0L
    @Volatile private var gpuDisabled = false
    private var workerStarted = false

    /** Non-blocking: hand the newest camera frame to the depth worker (older pending frames are dropped). */
    fun submit(frame: Bitmap) {
        if (status.value != "ready" && !status.value.startsWith("loading (GPU")) return
        latest.set(frame); synchronized(signal) { signal.notifyAll() }
        if (!workerStarted) { workerStarted = true; startWorker(); startWatchdog() }
    }

    private fun startWorker() {
        val gen = ++generation
        thread(name = "depth-worker-$gen") {
            while (gen == generation) {
                val f = latest.getAndSet(null)
                if (f == null) { synchronized(signal) { signal.wait(200) }; continue }
                try { estimate(f)?.let { m -> if (gen == generation) onDepth?.invoke(m) } }
                catch (t: Throwable) { Log.w(TAG, "depth frame failed", t); backendErrors = "depth: ${t.message?.take(80)}" }
            }
        }
    }

    private fun startWatchdog() = thread(name = "depth-watchdog", isDaemon = true) {
        while (true) {
            Thread.sleep(1000)
            val st = gpuInitStart
            if (st > 0 && System.currentTimeMillis() - st > 90_000) {
                Log.w(TAG, "GPU setup ($gpuStage) hung >90 s — abandoning it, restarting worker")
                gpuFailed[gpuStage.ifEmpty { "OPENCL" }] = "setup took >90 s (hung)"
                gpuInitStart = 0L; gpu = null; gpuTried = false
                if (gpuFailed.size >= 2) gpuDisabled = true                 // both backends failed → CPU only
                backendErrors = gpuFailNote()
                status.value = "ready"
                startWorker()                                       // old worker is stuck in native code; ignore it
            }
        }
    }

    private fun download(url: String, dst: File, i: Int, n: Int) {
        status.value = "downloading"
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

    /** Metric depth for an upright portrait frame, or null if not ready / rate-limited (caller keeps the last map). */
    private fun estimate(frame: Bitmap): DepthMap? {
        val r = loaded ?: return null; val s = cpu ?: return null; val e = env ?: return null
        val now = System.currentTimeMillis()
        if (now - lastRun < 1000L / maxFps.coerceAtLeast(1)) return null
        lastRun = now
        val t0 = System.nanoTime()
        if (!gpuTried) {
            gpuTried = true
            if (!gpuDisabled) { gpuInitStart = System.currentTimeMillis(); status.value = "loading (GPU ${r.label}: compiling kernels, first run only, up to 90 s)" }
            gpu = tryGpu(r)
            gpuInitStart = 0L
            if (status.value.startsWith("loading (GPU")) status.value = "ready"
            backend = when { gpu == null -> "ZipDepth ONNX CPU×$cpuThreads"; usedGpu -> "ZipDepth GPU ($gpuBackend)"; else -> "ZipDepth LiteRT CPU×$cpuThreads (XNNPACK)" } + " ${r.label} + DA2 anchor"
        }
        val sb = scaled!!
        Canvas(sb).drawBitmap(frame, null, Rect(0, 0, r.w, r.h), Paint(Paint.FILTER_BITMAP_FLAG))   // no new bitmap per frame
        sb.getPixels(px, 0, r.w, 0, 0, r.w, r.h)
        val plane = r.w * r.h
        val g = gpu
        if (g != null) {
            gpuIn.rewind()
            for (p in px) { gpuIn.putFloat(((p shr 16) and 0xFF) / 255f); gpuIn.putFloat(((p shr 8) and 0xFF) / 255f); gpuIn.putFloat((p and 0xFF) / 255f) }
            gpuIn.rewind(); gpuOut.rewind(); g.run(gpuIn, gpuOut); gpuOut.rewind(); gpuOut.asFloatBuffer().get(dBuf)
        } else {
            for (i in 0 until plane) {
                val p = px[i]
                chw[i] = ((p shr 16) and 0xFF) / 255f; chw[plane + i] = ((p shr 8) and 0xFF) / 255f; chw[2 * plane + i] = (p and 0xFF) / 255f
            }
            OnnxTensor.createTensor(e, FloatBuffer.wrap(chw), longArrayOf(1, 3, r.h.toLong(), r.w.toLong())).use { inp ->
                s.run(mapOf("image" to inp)).use { out -> (out[0] as OnnxTensor).floatBuffer.get(dBuf) }
            }
        }
        if (!anchorBusy && now - lastAnchor > ANCHOR_MS) { anchorBusy = true; lastAnchor = now; anchor(frame, dBuf.copyOf(), r) }
        val aa = a; val bb = b
        val z = FloatArray(plane) { 1f / (aa * dBuf[it] + bb).coerceAtLeast(1f / 30f) }
        lastMs = (System.nanoTime() - t0) / 1_000_000
        if (frames < 20) { frames++; sumMs += lastMs; if (frames == 20) startMs = sumMs / 20 }
        return DepthMap(z, r.w, r.h)
    }

    private fun anchor(frame: Bitmap, d: FloatArray, r: Res) {
        val bmp = (daBmp ?: Bitmap.createBitmap(DA_W, DA_H, Bitmap.Config.ARGB_8888).also { daBmp = it })
        Canvas(bmp).drawBitmap(frame, null, Rect(0, 0, DA_W, DA_H), Paint(Paint.FILTER_BITMAP_FLAG))
        bmp.getPixels(daPx, 0, DA_W, 0, 0, DA_W, DA_H)
        thread(name = "depth-anchor", priority = Thread.MIN_PRIORITY) {
            try {
                val s = da ?: return@thread; val e = env ?: return@thread
                val t0 = System.nanoTime(); val pl = DA_W * DA_H
                for (i in 0 until pl) {
                    val c = daPx[i]
                    daIn[i] = (((c shr 16) and 0xFF) / 255f - MEAN[0]) / STD[0]
                    daIn[pl + i] = (((c shr 8) and 0xFF) / 255f - MEAN[1]) / STD[1]
                    daIn[2 * pl + i] = ((c and 0xFF) / 255f - MEAN[2]) / STD[2]
                }
                val z = FloatArray(pl)
                OnnxTensor.createTensor(e, FloatBuffer.wrap(daIn), longArrayOf(1, 3, DA_H.toLong(), DA_W.toLong())).use { inp ->
                    s.run(mapOf("image" to inp)).use { out -> (out[0] as OnnxTensor).floatBuffer.get(z) }
                }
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
            } catch (t: Throwable) {
                Log.w(TAG, "anchor failed", t); backendErrors = "anchor: ${t.message?.take(80)}"
            } finally { anchorBusy = false }
        }
    }
}
