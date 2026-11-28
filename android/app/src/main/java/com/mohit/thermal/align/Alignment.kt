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
) {
    /** Matrix mapping thermal pixel coords (tw x th, already rotated/mirrored by AutoAlign.orient) → view pixels at distance [zMeters]. */
    fun matrix(viewW: Float, viewH: Float, tw: Int, th: Int, zMeters: Float): Matrix {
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
    }

    companion object {
        fun fromJson(j: JSONObject) = Alignment(
            j.optDouble("cx", 0.5).toFloat(), j.optDouble("cy", 0.5).toFloat(), j.optDouble("widthFrac", 1.0).toFloat(),
            j.optDouble("rotationDeg", 0.0).toFloat(), j.optInt("quarterTurns", 0), j.optBoolean("mirror", false),
            j.optDouble("parX", 0.0).toFloat(), j.optDouble("parY", 0.0).toFloat(),
        )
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
         * Measured on a real Pixel 10 Pro XL + HT-203U (in-app calibration at 1.5 m, 2026-11-28): the thermal view
         * covers ~65% of the main camera's width, offset right/down, rotated one quarter turn. Used as the default
         * on that model instead of the spec-derived estimate above.
         */
        val PIXEL_10_PRO_XL_MEASURED = Alignment(
            cx = 0.4696f, cy = 0.6098f, widthFrac = 0.6548f, rotationDeg = 2.25f, quarterTurns = 1, mirror = false,
            parX = 0.01438f, parY = 0.10785f,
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
    private val prefs = ctx.getSharedPreferences("alignment", Context.MODE_PRIVATE)
    private val key = "model:" + Build.MANUFACTURER + "/" + Build.MODEL

    fun load(): Alignment = prefs.getString(key, null)?.let { runCatching { Alignment.fromJson(JSONObject(it)) }.getOrNull() }
        ?: PhoneGeometry.defaultForThisPhone()

    fun save(a: Alignment) = prefs.edit().putString(key, a.toJson().toString()).apply()
    fun reset(): Alignment { prefs.edit().remove(key).apply(); return load() }

    var distanceM: Float
        get() = prefs.getFloat("distance", 1.5f)
        set(v) = prefs.edit().putFloat("distance", v).apply()
}
