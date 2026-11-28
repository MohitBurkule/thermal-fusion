package com.mohit.thermal.usb

import android.hardware.usb.UsbConstants
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbDeviceConnection
import android.hardware.usb.UsbEndpoint
import android.hardware.usb.UsbInterface
import android.hardware.usb.UsbManager
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.concurrent.thread

/**
 * Pure-Kotlin driver for HIK "HikCamera" USB thermal cameras (VID 0x2BDF, PID 0x0102 — sold as
 * HTI HT-203U / HT-105 and similar). No vendor SDK: the protocol is plain UVC over a bulk endpoint
 * plus a vendor extension unit (unit 10) used to switch the stream into "mode 8" =
 * factory-calibrated per-pixel temperatures. Protocol from github.com/Krastanov/ht-203u-linux,
 * cross-checked against libHCUSBSDK.so (USB_THERMAL_STREAM_PARAM, config 2038/2039).
 *
 * Mode-8 frame: u32 magic 0x70827773 | u32 headerLen | ... | u32 w,h @64 | header end
 *   then 256*192 u16 temperature codes (C = code/64 - 50) then 256*192 YUYV preview.
 * Mode 8 must be sent AFTER streaming has started, otherwise the camera ignores it.
 */
class HikThermalCamera(private val usb: UsbManager, private val device: UsbDevice) {

    companion object {
        const val VID = 0x2BDF
        const val PID = 0x0102
        const val W = 256
        const val H = 192
        private const val TAG = "HikThermal"
        private const val MAGIC = 0x70827773
        private const val XU_UNIT = 10
        private const val SEL_STREAM = 3
        private const val SEL_PROTOCOL = 4
        private const val SEL_SELECT = 5
        private const val UVC_SET_CUR = 0x01
        private const val UVC_GET_CUR = 0x81
        private const val UVC_GET_LEN = 0x85
        private const val TIMEOUT = 2000

        fun isThermal(d: UsbDevice) = d.vendorId == VID && d.productId == PID
    }

    /** One calibrated frame. [celsius] is row-major W*H. [yuyv] is the camera's own preview (may be null). */
    class Frame(val celsius: FloatArray, val yuyv: ByteArray?, val timestampNs: Long, val calibrated: Boolean)

    @Volatile var onFrame: ((Frame) -> Unit)? = null
    @Volatile var onError: ((String) -> Unit)? = null
    @Volatile var fps = 0f
        private set

    private var conn: UsbDeviceConnection? = null
    private val claimed = mutableListOf<UsbInterface>()
    @Volatile private var running = false
    private var worker: Thread? = null

    fun start() {
        if (running) return
        val c = usb.openDevice(device) ?: throw IllegalStateException("Cannot open USB device (permission?)")
        conn = c
        running = true
        worker = thread(name = "hik-thermal") {
            try {
                runStream(c)
            } catch (e: Exception) {
                Log.e(TAG, "stream failed", e)
                if (running) onError?.invoke(e.message ?: e.toString())
            } finally {
                cleanup()
            }
        }
    }

    fun stop() {
        running = false
        worker?.join(3000)
        worker = null
    }

    // ---- extension-unit control (wIndex = unit << 8 | interface 0) ----
    private fun xu(c: UsbDeviceConnection, selector: Int, request: Int, buf: ByteArray): Int {
        val type = if (request and 0x80 != 0) 0xA1 else 0x21
        return c.controlTransfer(type, request, selector shl 8, XU_UNIT shl 8, buf, buf.size, TIMEOUT)
    }

    private fun selectStream(c: UsbDeviceConnection): Int {
        xu(c, SEL_SELECT, UVC_SET_CUR, byteArrayOf(3, 5))
        val len = ByteArray(4)
        if (xu(c, SEL_STREAM, UVC_GET_LEN, len) < 2) throw IllegalStateException("stream-control length read failed")
        val size = ByteBuffer.wrap(len).order(ByteOrder.LITTLE_ENDIAN).int
        require(size in 2..512) { "bad stream-control length $size" }
        return size
    }

    private fun setMode(c: UsbDeviceConnection, mode: Int): Int {
        var size = selectStream(c)
        val payload = ByteArray(size).also { it[0] = 1; it[1] = mode.toByte() }
        if (xu(c, SEL_STREAM, UVC_SET_CUR, payload) != size) throw IllegalStateException("mode write failed")
        size = selectStream(c)
        val cur = ByteArray(size)
        xu(c, SEL_STREAM, UVC_GET_CUR, cur)
        return cur[1].toInt()
    }

    private fun runStream(c: UsbDeviceConnection) {
        // Claim control (0) + streaming (1) interfaces; force detaches any kernel driver.
        var streamIf: UsbInterface? = null
        for (i in 0 until device.interfaceCount) {
            val itf = device.getInterface(i)
            if (itf.id == 0 || itf.id == 1) {
                if (!c.claimInterface(itf, true)) throw IllegalStateException("claim interface ${itf.id} failed")
                claimed += itf
                if (itf.interfaceClass == UsbConstants.USB_CLASS_VIDEO && itf.interfaceSubclass == 2) streamIf = itf
            }
        }
        val sIf = streamIf ?: claimed.firstOrNull { it.id == 1 } ?: throw IllegalStateException("no streaming interface")
        var ep: UsbEndpoint? = null
        for (i in 0 until sIf.endpointCount) {
            val e = sIf.getEndpoint(i)
            if (e.direction == UsbConstants.USB_DIR_IN && e.type == UsbConstants.USB_ENDPOINT_XFER_BULK) ep = e
        }
        val inEp = ep ?: throw IllegalStateException("no bulk IN endpoint (camera not in bulk mode?)")

        // Vendor protocol check: selector 4 must read "2.0\0".
        xu(c, SEL_PROTOCOL, UVC_GET_LEN, ByteArray(4))
        val proto = ByteArray(4)
        xu(c, SEL_PROTOCOL, UVC_GET_CUR, proto)
        if (!(proto[0] == '2'.code.toByte() && proto[1] == '.'.code.toByte() && proto[2] == '0'.code.toByte()))
            Log.w(TAG, "unexpected control protocol ${proto.contentToString()}")

        // UVC probe/commit: format 1, frame 1, interval 400000 (25 fps). GET_MIN is NOT used (camera STALLs it).
        val probe = ByteBuffer.allocate(34).order(ByteOrder.LITTLE_ENDIAN).apply {
            putShort(1); put(1); put(1); putInt(400000)
        }.array()
        if (c.controlTransfer(0x21, UVC_SET_CUR, 0x0100, 1, probe, 34, TIMEOUT) != 34) throw IllegalStateException("UVC probe failed")
        val neg = ByteArray(34)
        if (c.controlTransfer(0xA1, UVC_GET_CUR, 0x0100, 1, neg, 34, TIMEOUT) != 34) throw IllegalStateException("UVC probe read failed")
        val nb = ByteBuffer.wrap(neg).order(ByteOrder.LITTLE_ENDIAN)
        val payloadSize = nb.getInt(22).coerceIn(512, 1024 * 1024)
        if (c.controlTransfer(0x21, UVC_SET_CUR, 0x0200, 1, neg, 34, TIMEOUT) != 34) throw IllegalStateException("UVC commit failed")

        val pkt = ByteArray(payloadSize)
        val frame = ByteArrayBuilder(256 * 1024)
        var fid = -1
        var received = 0
        var modeSent = false
        var tCount = System.nanoTime()
        while (running) {
            val n = c.bulkTransfer(inEp, pkt, pkt.size, TIMEOUT)
            if (n < 0) { if (!running) break; throw IllegalStateException("USB read failed — camera unplugged?") }
            if (n < 2) continue
            val hl = pkt[0].toInt() and 0xFF
            val flags = pkt[1].toInt() and 0xFF
            if (hl < 2 || hl > n) continue
            if (flags and 0x40 != 0) { frame.reset(); continue }       // error bit
            val f = flags and 1
            if (fid >= 0 && f != fid && frame.size > 0) {               // FID toggled: previous frame done
                received++; handle(frame.toArray(), received); frame.reset()
            }
            fid = f
            frame.append(pkt, hl, n - hl)
            if (flags and 0x02 != 0) {                                  // EOF
                received++; handle(frame.toArray(), received); frame.reset()
            }
            if (!modeSent && received >= 5) {
                val m = setMode(c, 8)
                Log.i(TAG, "mode 8 requested, camera reports $m")
                modeSent = true
            }
            val now = System.nanoTime()
            if (now - tCount > 1_000_000_000L) { fps = (framesOut - lastFps) * 1e9f / (now - tCount); lastFps = framesOut; tCount = now }
        }
        try { setMode(c, 1) } catch (_: Exception) {}  // best-effort restore of default stream
    }

    @Volatile private var framesOut = 0
    private var lastFps = 0

    private fun handle(buf: ByteArray, index: Int) {
        if (index < 5 || buf.size < 72) return
        val bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN)
        val ts = System.nanoTime()
        if (bb.getInt(0) == MAGIC) {
            val headerLen = bb.getInt(4)
            if (headerLen !in 72..65536) return
            val off = headerLen + 4
            if (buf.size < off + W * H * 4) return                      // incomplete transition frame
            if (bb.getInt(64) == 0) return                              // header not initialised yet
            val c = FloatArray(W * H)
            for (i in 0 until W * H) c[i] = (bb.getShort(off + i * 2).toInt() and 0xFFFF) / 64f - 50f
            val yuyv = buf.copyOfRange(off + W * H * 2, off + W * H * 4)
            framesOut++
            onFrame?.invoke(Frame(c, yuyv, ts, calibrated = true))
        } else if (buf.size == W * 392 * 2) {
            // Default stream (mode 8 not active yet): upper plane = raw counts, row 388 = camera summary.
            val meta = 388 * W * 2
            if ((bb.getShort(meta).toInt() and 0xFFFF) != 0xFFFF) return
            val code = { o: Int -> (bb.getShort(meta + o).toInt() and 0xFFFF) / 64f - 50f }
            val tMax = code(4); val tMin = code(10)
            var cMin = Int.MAX_VALUE; var cMax = Int.MIN_VALUE
            val counts = IntArray(W * H) { (bb.getShort(it * 2).toInt() and 0xFFFF).also { v -> if (v < cMin) cMin = v; if (v > cMax) cMax = v } }
            if (cMax - cMin < 5 || tMax <= tMin) return
            val a = (tMax - tMin) / (cMax - cMin)
            val c = FloatArray(W * H) { tMin + (counts[it] - cMin) * a }
            framesOut++
            onFrame?.invoke(Frame(c, null, ts, calibrated = false))
        }
    }

    private fun cleanup() {
        val c = conn ?: return
        for (itf in claimed.asReversed()) runCatching { c.releaseInterface(itf) }
        claimed.clear()
        runCatching { c.close() }
        conn = null
        running = false
    }

    private class ByteArrayBuilder(cap: Int) {
        private var a = ByteArray(cap)
        var size = 0; private set
        fun append(src: ByteArray, off: Int, len: Int) {
            if (size + len > a.size) a = a.copyOf(maxOf(a.size * 2, size + len))
            if (size + len > 1024 * 1024) { size = 0; return }
            System.arraycopy(src, off, a, size, len); size += len
        }
        fun reset() { size = 0 }
        fun toArray(): ByteArray = a.copyOf(size)
    }
}
