package com.indoornav.logger

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

data class PathPoint(val x: Float, val y: Float)

/**
 * Lightweight on-device Pedestrian Dead Reckoning engine (fallback when no ML checkpoint is loaded).
 */
class LivePdrEngine(var weinbergK: Double = 0.46) {
    private var headingRad: Double = 0.0
    private var lastGyroTsNs: Long = 0L
    private var lastStepTsNs: Long = 0L
    private var prevFilteredMag: Double = 0.0
    private var rising = false
    private var peakVal: Double = 0.0
    private var valleyVal: Double = 0.0

    var stepCount: Int = 0
        private set
    var x: Double = 0.0
        private set
    var y: Double = 0.0
        private set
    val path: MutableList<PathPoint> = mutableListOf(PathPoint(0f, 0f))

    fun currentHeadingDeg(): Double = headingRad * 180.0 / PI

    fun reset() {
        headingRad = 0.0
        lastGyroTsNs = 0L
        lastStepTsNs = 0L
        prevFilteredMag = 0.0
        rising = false
        peakVal = 0.0
        valleyVal = 0.0
        stepCount = 0
        x = 0.0
        y = 0.0
        path.clear()
        path.add(PathPoint(0f, 0f))
    }

    fun onSample(type: String, tsNs: Long, sx: Float, sy: Float, sz: Float) {
        if (type == "gyroscope") {
            if (lastGyroTsNs != 0L) {
                val dt = (tsNs - lastGyroTsNs) * 1e-9
                if (dt in 0.0..0.25) {
                    headingRad = wrapAngle(headingRad + sz * dt)
                }
            }
            lastGyroTsNs = tsNs
            return
        }
        if (type != "accelerometer") return

        val mag = sqrt((sx * sx + sy * sy + sz * sz).toDouble()) - 9.80665
        val filtered = 0.25 * mag + 0.75 * prevFilteredMag

        if (filtered > prevFilteredMag) {
            rising = true
            peakVal = maxOf(peakVal, filtered)
        } else if (rising && filtered < prevFilteredMag) {
            rising = false
            val dtStep = (tsNs - lastStepTsNs) * 1e-9
            if (peakVal > 0.9 && (lastStepTsNs == 0L || dtStep >= 0.30)) {
                val swing = maxOf(0.1, peakVal - valleyVal)
                val stride = (weinbergK * swing.pow(0.25)).coerceIn(0.35, 1.25)
                x += stride * cos(headingRad)
                y += stride * sin(headingRad)
                stepCount += 1
                lastStepTsNs = tsNs
                path.add(PathPoint(x.toFloat(), y.toFloat()))
                valleyVal = filtered
                peakVal = 0.0
            }
        } else if (filtered < valleyVal) {
            valleyVal = filtered
        }
        prevFilteredMag = filtered
    }

    private fun wrapAngle(a: Double): Double {
        var r = (a + PI) % (2.0 * PI)
        if (r < 0) r += 2.0 * PI
        return r - PI
    }
}
