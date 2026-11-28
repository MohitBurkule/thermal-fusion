package com.mohit.thermal.align

import android.content.Context
import android.graphics.Matrix
import android.os.Build
import org.json.JSONObject
import kotlin.math.atan
import kotlin.math.tan

/**
 * Where the thermal image sits on top of the phone's camera image.
 *
 * Everything is in *view fractions* of the RGB preview box (which shows the full 3:4 sensor, portrait):
 * x in 0..1 across, y in 0..1 down. The USB-C thermal camera is rigidly attached, so for one phone
 * model only two things change between shots: nothing (fixed pose) and the **parallax shift**, which
 * is (baseline / distance). We store the pose "at infinity" plus a parallax vector per metre⁻¹:
 *
 *   centre(Z) = centreInf + parallax / Z
 *
 * so one calibration works at every distance. Distance comes from a slider or [AutoAlign].
 */
data class Alignment(
    val cx: Float = 0.5f,          // thermal centre at infinity (fraction of view width)
    val cy: Float = 0.5f,          // ... (fraction of view height)
    val widthFrac: Float = 1.0f,   // thermal image width as a fraction of view width
    val rotationDeg: Float = 0f,   // fine rotation
    val quarterTurns: Int = 0,     // 0..3 coarse rotation of the thermal sensor image
    val mirror: Boolean = false,
    val parX: Float = 0f,          // parallax shift (view-width fractions) per 1/m
    val parY: Float = 0f,          // parallax shift (view-height fractions) per 1/m
    val stereo: StereoCal? = null, // when present, replaces the 2-D model with the calibrated stereo homography
) {
    /** Matrix mapping thermal pixel coords (tw x th, already rotated/mirrored by AutoAlign.orient) → view pixels at distance [zMeters]. */
    fun matrix(viewW: Float, viewH: Float, tw: Int, th: Int, zMeters: Float): Matrix {
        stereo?.let { sc ->
            val h = sc.homography(viewW, viewH, zMeters)
            // calibration K refers to sc.thW x sc.thH; scale if the oriented frame differs
            return Matrix().apply { setValues(h); preScale(sc.thW.toFloat() / tw, sc.thH.toFloat() / th) }
        }
        val inv = if (zMeters.isInfinite() || zMeters <= 0f) 0f else 1f / zMeters
        val cxPx = (cx + parX * inv) * viewW
        val cyPx = (cy + parY * inv) * viewH
        val s = widthFrac * viewW / tw
        return Matrix().apply {
            postTranslate(-tw / 2f, -th / 2f)
            postScale(s, s)
            postRotate(rotationDeg)
            postTranslate(cxPx, cyPx)
        }
    }

    fun toJson() = JSONObject().apply {
        put("cx", cx); put("cy", cy); put("widthFrac", widthFrac); put("rotationDeg", rotationDeg)
        put("quarterTurns", quarterTurns); put("mirror", mirror); put("parX", parX); put("parY", parY)
        stereo?.let { put("stereo", JSONObject(it.json)) }
    }

    companion object {
        fun fromJson(j: JSONObject) = Alignment(
            j.optDouble("cx", 0.5).toFloat(), j.optDouble("cy", 0.5).toFloat(), j.optDouble("widthFrac", 1.0).toFloat(),
            j.optDouble("rotationDeg", 0.0).toFloat(), j.optInt("quarterTurns", 0), j.optBoolean("mirror", false),
            j.optDouble("parX", 0.0).toFloat(), j.optDouble("parY", 0.0).toFloat(),
        )
    }
}

/**
 * Full stereo calibration from tools/calibrate_stereo.py (OpenCV): intrinsics of both cameras and the rigid
 * transform thermal → phone camera. With it, the thermal→photo mapping for a scene plane at depth Z is the
 * plane-induced homography  H(Z) = K_rgb · (R + T·nᵀ / Z) · K_th⁻¹,  n = (0,0,1) — exact for any distance.
 * Lens distortion is not applied to the live overlay (small at this FOV); the PC tools undistort for analysis.
 */
data class StereoCal(
    val kTh: DoubleArray,        // 3x3 row-major, thermal pixels (oriented image, tw x th)
    val thW: Int, val thH: Int,
    val kRgbNorm: DoubleArray,   // 3x3 row-major, normalised by photo width/height (resolution-independent)
    val r: DoubleArray,          // 3x3 row-major
    val t: DoubleArray,          // metres
    val quarterTurns: Int, val mirror: Boolean,
    val rmsPx: Double, val baselineMm: Double,
    val json: String,
) {
    /** 3x3 homography (row-major) thermal px → view px, view = photo FOV scaled to [viewW] x [viewH]. */
    fun homography(viewW: Float, viewH: Float, zMeters: Float): FloatArray {
        val z = if (zMeters.isInfinite() || zMeters <= 0f) 1e6 else zMeters.toDouble()
        val kr = doubleArrayOf(kRgbNorm[0] * viewW, 0.0, kRgbNorm[2] * viewW, 0.0, kRgbNorm[4] * viewH, kRgbNorm[5] * viewH, 0.0, 0.0, 1.0)
        val m = r.copyOf(); m[2] += t[0] / z; m[5] += t[1] / z; m[8] += t[2] / z       // R + T·nᵀ/Z
        val h = mul(mul(kr, m), inv3(kTh))
        return FloatArray(9) { (h[it] / h[8]).toFloat() }
    }

    companion object {
        fun parse(text: String): StereoCal {
            val j = JSONObject(text)
            fun mat(a: org.json.JSONArray) = DoubleArray(9) { a.getJSONArray(it / 3).getDouble(it % 3) }
            val th = j.getJSONObject("thermal"); val rgb = j.getJSONObject("rgb")
            val o = th.optJSONObject("orientation")
            return StereoCal(
                mat(th.getJSONArray("K")), th.getJSONArray("size").getInt(0), th.getJSONArray("size").getInt(1),
                mat(rgb.getJSONArray("K_normalized")), mat(j.getJSONArray("R")),
                DoubleArray(3) { j.getJSONArray("T_m").getDouble(it) },
                o?.optInt("quarterTurns", 0) ?: 0, o?.optBoolean("mirror", false) ?: false,
                j.optDouble("stereo_rms_px", Double.NaN), j.optDouble("baseline_mm", Double.NaN), text,
            )
        }
        private fun mul(a: DoubleArray, b: DoubleArray) = DoubleArray(9) { i -> (0..2).sumOf { k -> a[i / 3 * 3 + k] * b[k * 3 + i % 3] } }
        private fun inv3(m: DoubleArray): DoubleArray {
            val a = m[0]; val b = m[1]; val c = m[2]; val d = m[3]; val e = m[4]; val f = m[5]; val g = m[6]; val h = m[7]; val i = m[8]
            val det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
            return doubleArrayOf((e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det,
                (f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det,
                (d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det)
        }
    }
}

/** Physical description used to compute a starting alignment for a phone model. */
data class PhoneGeometry(
    val name: String,
    val mainCamDiagFovDeg: Float,     // main rear camera, full 4:3 sensor
    val camToThermalDownMm: Float,    // thermal lens is this far below the main lens (portrait, from the back)
    val camToThermalRightMm: Float,   // ... and this far towards the screen-right side (as seen in the preview)
    val thermalHFovDeg: Float = 56f,  // HT-203U: 56° x 42°, f = 3.2 mm
) {
    fun defaultAlignment(): Alignment {
        // Portrait: view width = sensor short side (3), view height = long side (4).
        val tDiag = tan(Math.toRadians(mainCamDiagFovDeg / 2.0))
        val tShort = tDiag * 3 / 5   // half-width tangent
        val tLong = tDiag * 4 / 5    // half-height tangent
        val widthFrac = (tan(Math.toRadians(thermalHFovDeg / 2.0)) / tShort).toFloat()
        // Parallax: lens offset B at distance Z subtends B/Z; view spans 2*tan(half-fov).
        val parY = (camToThermalDownMm / 1000.0 / (2 * tLong)).toFloat()
        val parX = (camToThermalRightMm / 1000.0 / (2 * tShort)).toFloat()
        return Alignment(widthFrac = widthFrac, parX = parX, parY = parY)
    }

    companion object {
        /**
         * Pixel 10 Pro XL: 162.8 x 76.6 mm; main camera 50 MP f/1.68, 82° diagonal FOV.
         * Main lens sits in the camera bar ~20 mm below the top edge; the USB-C port is bottom-centre and the
         * thermal lens protrudes ~8 mm below the bottom edge → ~150 mm vertical baseline, small sideways offset.
         * These are starting values; one on-device calibration replaces them.
         */
        val PIXEL_10_PRO_XL = PhoneGeometry("Pixel 10 Pro XL", 82f, camToThermalDownMm = 150f, camToThermalRightMm = 15f)
        val GENERIC = PhoneGeometry("Generic phone", 80f, camToThermalDownMm = 140f, camToThermalRightMm = 0f)

        /**
         * Fitted for Pixel 10 Pro XL + HT-203U from a hot-mug distance sweep plus annotated scenes (185 point pairs,
         * 0.9–4 m, depths from the same on-device depth model): median error 3.0% of the frame vs 6.3% for the
         * earlier hand alignment (far objects 2.3% vs 10.6%). Used as the default on that model.
         */
        val PIXEL_10_PRO_XL_MEASURED = Alignment(
            cx = 0.5049f, cy = 0.4474f, widthFrac = 0.6194f, rotationDeg = 0.165f,
            quarterTurns = 1, mirror = false, parX = -0.0136f, parY = 0.2803f,
        )

        fun defaultForThisPhone(): Alignment =
            if (Build.MODEL.contains("Pixel 10 Pro XL", ignoreCase = true)) PIXEL_10_PRO_XL_MEASURED else forThisPhone().defaultAlignment()

        fun forThisPhone(): PhoneGeometry =
            if (Build.MODEL.contains("Pixel 10 Pro XL", ignoreCase = true)) PIXEL_10_PRO_XL else GENERIC

        fun hFovFromDiag(diagDeg: Float) = Math.toDegrees(2 * atan(tan(Math.toRadians(diagDeg / 2.0)) * 3 / 5)).toFloat()
    }
}

/** Per-phone-model persistence: calibration is shared by every unit of the same model. */
class AlignmentStore(ctx: Context) {
    companion object { const val CAL_VERSION = 2 }
    private val prefs = ctx.getSharedPreferences("alignment", Context.MODE_PRIVATE)
    private val key = "model:" + Build.MANUFACTURER + "/" + Build.MODEL

    fun load(): Alignment {
        if (prefs.getInt("calVersion", 1) < CAL_VERSION) {           // one-time upgrade to the fitted calibration
            prefs.edit().remove(key).putInt("calVersion", CAL_VERSION).apply()
        }
        val base = prefs.getString(key, null)?.let { runCatching { Alignment.fromJson(JSONObject(it)) }.getOrNull() }
            ?: PhoneGeometry.defaultForThisPhone()
        val sc = prefs.getString("$key:stereo", null)?.let { runCatching { StereoCal.parse(it) }.getOrNull() }
        return if (sc != null) base.copy(stereo = sc, quarterTurns = sc.quarterTurns, mirror = sc.mirror) else base
    }

    /** Import a calibration.json from tools/calibrate_stereo.py; throws if it doesn't parse. */
    fun importStereo(text: String): Alignment {
        StereoCal.parse(text)
        prefs.edit().putString("$key:stereo", text).apply()
        return load()
    }

    fun clearStereo(): Alignment { prefs.edit().remove("$key:stereo").apply(); return load() }

    fun save(a: Alignment) = prefs.edit().putString(key, a.toJson().toString()).apply()
    fun reset(): Alignment { prefs.edit().remove(key).apply(); return load() }  // keeps an imported stereo calibration

    var distanceM: Float
        get() = prefs.getFloat("distance", 1.5f)
        set(v) = prefs.edit().putFloat("distance", v).apply()
}
