package com.mohit.thermal

import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Bitmap
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbManager
import android.os.Build
import androidx.core.content.ContextCompat
import com.mohit.thermal.align.AutoAlign
import com.mohit.thermal.render.Palette
import com.mohit.thermal.render.ThermalRenderer
import com.mohit.thermal.usb.HikThermalCamera
import kotlinx.coroutines.flow.MutableStateFlow
import java.util.concurrent.atomic.AtomicReference

/** Owns the USB camera: permission, plug/unplug, frames → rendered bitmap + stats. */
class ThermalController(private val ctx: Context) {
    data class View(
        val bitmap: Bitmap? = null,       // upscaled, oriented thermal image
        val tw: Int = 256, val th: Int = 192,  // oriented thermal size (before upscale)
        val stats: ThermalRenderer.Stats? = null,
        val celsius: FloatArray? = null,  // oriented
        val calibrated: Boolean = false,
        val fps: Float = 0f,
        val frameNs: Long = 0,
    )

    val status = MutableStateFlow("Plug in the thermal camera (USB-C)")
    val view = MutableStateFlow(View())
    val renderer = ThermalRenderer()
    @Volatile var palette = Palette.IRON
    @Volatile var quarterTurns = 0
    @Volatile var mirror = false
    /** Raw (un-oriented) frame listener, e.g. the video recorder. */
    val rawListener = AtomicReference<((HikThermalCamera.Frame) -> Unit)?>(null)

    private var rotated: ThermalRenderer? = null
    private val usb = ctx.getSystemService(Context.USB_SERVICE) as UsbManager
    private var cam: HikThermalCamera? = null
    private val action = ctx.packageName + ".USB_PERMISSION"

    private val receiver = object : BroadcastReceiver() {
        override fun onReceive(c: Context, i: Intent) {
            val dev: UsbDevice? = if (Build.VERSION.SDK_INT >= 33) i.getParcelableExtra(UsbManager.EXTRA_DEVICE, UsbDevice::class.java)
            else @Suppress("DEPRECATION") i.getParcelableExtra(UsbManager.EXTRA_DEVICE)
            when (i.action) {
                action -> if (dev != null && usb.hasPermission(dev)) open(dev) else status.value = "USB permission denied"
                UsbManager.ACTION_USB_DEVICE_ATTACHED -> dev?.let { connect(it) }
                UsbManager.ACTION_USB_DEVICE_DETACHED -> if (dev != null && HikThermalCamera.isThermal(dev)) close("Thermal camera unplugged")
            }
        }
    }

    fun start() {
        val f = IntentFilter().apply { addAction(action); addAction(UsbManager.ACTION_USB_DEVICE_ATTACHED); addAction(UsbManager.ACTION_USB_DEVICE_DETACHED) }
        ContextCompat.registerReceiver(ctx, receiver, f, ContextCompat.RECEIVER_NOT_EXPORTED)
        usb.deviceList.values.firstOrNull(HikThermalCamera::isThermal)?.let { connect(it) }
    }

    fun stop() {
        runCatching { ctx.unregisterReceiver(receiver) }
        close(null)
    }

    /** Retry after a denied permission / unplug: find the thermal camera again and ask for permission. */
    fun reconnect() {
        val dev = usb.deviceList.values.firstOrNull(HikThermalCamera::isThermal)
        if (dev == null) { status.value = "Thermal camera not found — plug it into the USB-C port"; return }
        if (cam == null) connect(dev)
    }

    fun connect(dev: UsbDevice) {
        if (!HikThermalCamera.isThermal(dev) || cam != null) return
        if (usb.hasPermission(dev)) { open(dev); return }
        status.value = "Asking for USB permission…"
        val flags = if (Build.VERSION.SDK_INT >= 31) PendingIntent.FLAG_MUTABLE else 0
        usb.requestPermission(dev, PendingIntent.getBroadcast(ctx, 0, Intent(action).setPackage(ctx.packageName), flags))
    }

    private fun open(dev: UsbDevice) {
        if (cam != null) return
        val c = HikThermalCamera(usb, dev)
        c.onFrame = ::onFrame
        c.onError = { e -> close("Camera error: $e") }
        cam = c
        status.value = "Starting thermal stream…"
        try { c.start() } catch (e: Exception) { close("Open failed: ${e.message}") }
    }

    private fun close(msg: String?) {
        cam?.stop(); cam = null
        msg?.let { status.value = it }
        view.value = View()
    }

    /** Last ~1.5 s of raw frames, for picking the thermal frame closest in time to a photo. */
    private val recent = ArrayDeque<HikThermalCamera.Frame>()

    /** Raw (native-orientation) frame whose timestamp is nearest [tsNanos] (System.nanoTime clock). */
    fun closestFrame(tsNanos: Long): HikThermalCamera.Frame? = synchronized(recent) {
        recent.minByOrNull { kotlin.math.abs(it.timestampNs - tsNanos) }
    }

    private fun onFrame(f: HikThermalCamera.Frame) {
        synchronized(recent) { recent.addLast(f); while (recent.size > 40) recent.removeFirst() }
        rawListener.get()?.invoke(f)
        val (o, w, h) = AutoAlign.orient(f.celsius, HikThermalCamera.W, HikThermalCamera.H, quarterTurns, mirror)
        val r = if (w == renderer.w) renderer else (rotated?.takeIf { it.w == w } ?: ThermalRenderer(w, h).also { rotated = it })
            .also { it.scale = renderer.scale; it.rangeLo = renderer.rangeLo; it.rangeHi = renderer.rangeHi }
        val st = r.stats(o)
        val bmp = r.render(o, palette, st).copy(Bitmap.Config.ARGB_8888, false)
        status.value = if (f.calibrated) "Calibrated temperatures" else "Estimated temperatures (switching to calibrated mode…)"
        view.value = View(bmp, w, h, st, o, f.calibrated, cam?.fps ?: 0f, f.timestampNs)
    }
}
