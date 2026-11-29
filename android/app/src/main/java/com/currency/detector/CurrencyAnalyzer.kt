package com.currency.detector

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONArray
import java.io.ByteArrayOutputStream
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Stage 2 Color-Aware Deep Neural Classifier running on-device via ONNX Runtime.
 *
 * Applies a 4-gate verification pipeline before accepting a detection so random
 * room clutter, blank walls, desks, and hands stay silent:
 * 1. Spatial texture, lighting, and 4-quadrant detail gate
 * 2. High-confidence, margin, and non-unknown probability gate
 * 3. Multi-scale inner 80% crop consistency check
 * 4. HSV chrominance consistency guard
 */
class CurrencyAnalyzer(
    context: Context,
    private val onResult: (detectedNotes: List<String>, topConfidence: Float, fps: Double, latencyMs: Long) -> Unit
) : ImageAnalysis.Analyzer {

    private data class EvalResult(
        val topLabel: String,
        val topConf: Float,
        val margin: Float,
        val unknownProb: Float
    )

    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private var classNames: List<String> = listOf(
        "INR_10", "INR_20", "INR_50", "INR_100", "INR_200", "INR_500", "INR_2000", "unknown"
    )

    private var frameCount = 0
    private var lastFpsTimestamp = System.currentTimeMillis()
    private var currentFps = 0.0

    // Pre-allocated reusable buffers to avoid GC pressure
    private val tensorWidth = 224
    private val tensorHeight = 224
    private val floatBuffer: FloatBuffer = FloatBuffer.allocate(1 * 3 * tensorHeight * tensorWidth)
    private val pixelArray = IntArray(tensorWidth * tensorHeight)
    private val innerPixelArray = IntArray(tensorWidth * tensorHeight)
    private val inputShape = longArrayOf(1, 3, tensorHeight.toLong(), tensorWidth.toLong())

    // Teachable Machine [-1, 1] normalization constants: (cVal - 0.5) / 0.5 == cVal * 2 - 1
    private val mean = floatArrayOf(0.5f, 0.5f, 0.5f)
    private val std = floatArrayOf(0.5f, 0.5f, 0.5f)

    // Reusable histograms for zero-allocation O(N) HSV median calculation
    private val histH = IntArray(361)
    private val histS = IntArray(256)
    private val histV = IntArray(256)
    private val hsvTmp = FloatArray(3)

    init {
        try {
            ortEnv = OrtEnvironment.getEnvironment()

            val modelBytes = context.assets.open("classifier.onnx").use { input ->
                val buffer = ByteArrayOutputStream()
                val data = ByteArray(8192)
                var count: Int
                while (input.read(data).also { count = it } != -1) {
                    buffer.write(data, 0, count)
                }
                buffer.toByteArray()
            }

            val sessionOptions = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(2)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            ortSession = ortEnv?.createSession(modelBytes, sessionOptions)

            context.assets.open("classes.json").use { input ->
                val jsonStr = input.bufferedReader().use { it.readText() }
                val jsonArr = JSONArray(jsonStr)
                val list = mutableListOf<String>()
                for (i in 0 until jsonArr.length()) {
                    list.add(jsonArr.getString(i))
                }
                if (list.isNotEmpty()) {
                    classNames = list
                }
            }
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }

    override fun analyze(image: ImageProxy) {
        val startTime = System.currentTimeMillis()
        val detectedNotes = mutableListOf<String>()
        var topConfResult = 0.0f

        var uprightBitmap: Bitmap? = null
        var crop: Bitmap? = null

        try {
            val session = ortSession
            val env = ortEnv

            if (session != null && env != null) {
                val baseBitmap = image.toBitmap()
                val rotationDegrees = image.imageInfo.rotationDegrees
                uprightBitmap = if (rotationDegrees != 0) {
                    val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
                    Bitmap.createBitmap(baseBitmap, 0, 0, baseBitmap.width, baseBitmap.height, matrix, true).also {
                        if (it != baseBitmap) baseBitmap.recycle()
                    }
                } else {
                    baseBitmap
                }

                val bw = uprightBitmap.width
                val bh = uprightBitmap.height

                // Center crop matching the 2:1 viewfinder guide box
                val cropW: Int
                val cropH: Int
                if (bw < bh) {
                    cropW = (bw * 0.88f).toInt()
                    cropH = (cropW / 2).coerceAtMost((bh * 0.50f).toInt())
                } else {
                    cropH = (bh * 0.80f).toInt()
                    cropW = (cropH * 2).coerceAtMost((bw * 0.90f).toInt())
                }

                val cropX = ((bw - cropW) / 2).coerceAtLeast(0)
                val cropY = ((bh - cropH) / 2).coerceAtLeast(0)

                crop = Bitmap.createBitmap(uprightBitmap, cropX, cropY, cropW, cropH)
                if (crop != uprightBitmap) {
                    uprightBitmap.recycle()
                    uprightBitmap = null
                }

                var accepted = evaluateCropWithGates(session, env, crop)

                // If horizontal crop didn't pass, test 90-degree vertical note orientation
                if (accepted == null) {
                    val rotMatrix = Matrix().apply { postRotate(90f) }
                    val rotCrop = Bitmap.createBitmap(crop, 0, 0, crop.width, crop.height, rotMatrix, true)
                    try {
                        accepted = evaluateCropWithGates(session, env, rotCrop)
                    } finally {
                        if (rotCrop != crop) rotCrop.recycle()
                    }
                }

                if (accepted != null) {
                    topConfResult = accepted.second
                    val denom = accepted.first.removePrefix("INR_")
                    detectedNotes.add(denom)
                }
            }
        } catch (e: Exception) {
            e.printStackTrace()
        } finally {
            crop?.recycle()
            uprightBitmap?.recycle()

            val latencyMs = System.currentTimeMillis() - startTime
            frameCount++
            val now = System.currentTimeMillis()
            if (now - lastFpsTimestamp >= 1000) {
                currentFps = frameCount * 1000.0 / (now - lastFpsTimestamp)
                frameCount = 0
                lastFpsTimestamp = now
            }

            onResult(detectedNotes, topConfResult, currentFps, latencyMs)
            image.close()
        }
    }

    /**
     * Run all 4 gates on a candidate banknote crop:
     * 1. Texture, lighting, and 4-quadrant detail gate
     * 2. Classifier confidence >= 0.88, margin >= 0.60, unknown <= 0.05
     * 3. Inner 80% zoomed crop agrees on the same denomination (>= 0.75)
     * 4. HSV color signature does not contradict the predicted denomination
     */
    private fun evaluateCropWithGates(
        session: OrtSession,
        env: OrtEnvironment,
        sourceCrop: Bitmap
    ): Pair<String, Float>? {
        val scaled = Bitmap.createScaledBitmap(sourceCrop, tensorWidth, tensorHeight, true)
        try {
            scaled.getPixels(pixelArray, 0, tensorWidth, 0, 0, tensorWidth, tensorHeight)

            // Gate 1: Spatial texture & lighting check
            if (!passesTextureAndLightingGate(pixelArray)) {
                return null
            }

            // Gate 2: Primary classifier check
            val res = evaluateBitmap(session, env, pixelArray)
            if (res.topLabel == "unknown" ||
                !res.topLabel.startsWith("INR_") ||
                res.topConf < 0.88f ||
                res.margin < 0.60f ||
                res.unknownProb > 0.05f
            ) {
                return null
            }

            // Gate 3: Multi-scale inner 80% crop consistency check
            val insetX = (sourceCrop.width * 0.10f).toInt()
            val insetY = (sourceCrop.height * 0.10f).toInt()
            val innerW = (sourceCrop.width - 2 * insetX).coerceAtLeast(16)
            val innerH = (sourceCrop.height - 2 * insetY).coerceAtLeast(16)
            val innerCrop = Bitmap.createBitmap(sourceCrop, insetX, insetY, innerW, innerH)
            val innerScaled = Bitmap.createScaledBitmap(innerCrop, tensorWidth, tensorHeight, true)
            val innerRes: EvalResult
            try {
                innerScaled.getPixels(innerPixelArray, 0, tensorWidth, 0, 0, tensorWidth, tensorHeight)
                innerRes = evaluateBitmap(session, env, innerPixelArray)
            } finally {
                if (innerScaled != innerCrop) innerScaled.recycle()
                innerCrop.recycle()
            }

            if (innerRes.topLabel != res.topLabel || innerRes.topConf < 0.75f) {
                return null
            }

            // Gate 4: HSV color contradiction guard
            if (!passesHsvColorGate(pixelArray, res.topLabel)) {
                return null
            }

            return Pair(res.topLabel, res.topConf)
        } finally {
            if (scaled != sourceCrop) scaled.recycle()
        }
    }

    private fun passesTextureAndLightingGate(pixels: IntArray): Boolean {
        val step = 4
        var sumLuma = 0.0
        var sumSqLuma = 0.0
        var lumaCount = 0

        for (y in 0 until tensorHeight step step) {
            val row = y * tensorWidth
            for (x in 0 until tensorWidth step step) {
                val p = pixels[row + x]
                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF
                val luma = 0.299f * r + 0.587f * g + 0.114f * b
                sumLuma += luma
                sumSqLuma += luma * luma
                lumaCount++
            }
        }

        if (lumaCount == 0) return false
        val meanLuma = (sumLuma / lumaCount).toFloat()
        val varLuma = ((sumSqLuma / lumaCount) - meanLuma * meanLuma).coerceAtLeast(0.0)
        val stdLuma = sqrt(varLuma).toFloat()

        if (meanLuma < 32.0f || meanLuma > 240.0f || stdLuma < 16.0f) {
            return false
        }

        var totalEdge = 0L
        var totalSamples = 0
        val quadEdge = LongArray(4)
        val quadSamples = IntArray(4)
        val halfH = tensorHeight / 2
        val halfW = tensorWidth / 2

        for (y in 0 until tensorHeight - step step step) {
            val r1 = y * tensorWidth
            val r2 = (y + step) * tensorWidth
            val qy = if (y < halfH) 0 else 2
            for (x in 0 until tensorWidth - step step step) {
                val p1 = (pixels[r1 + x] shr 8) and 0xFF
                val p2 = (pixels[r1 + x + step] shr 8) and 0xFF
                val p3 = (pixels[r2 + x] shr 8) and 0xFF
                val diff = abs(p2 - p1) + abs(p3 - p1)
                totalEdge += diff
                totalSamples++
                val qIdx = qy + (if (x < halfW) 0 else 1)
                quadEdge[qIdx] += diff
                quadSamples[qIdx]++
            }
        }

        val avgEdge = totalEdge.toFloat() / totalSamples.coerceAtLeast(1)
        if (avgEdge < 10.0f) return false

        for (q in 0 until 4) {
            val qe = quadEdge[q].toFloat() / quadSamples[q].coerceAtLeast(1)
            if (qe < 4.5f) return false
        }

        return true
    }

    private fun passesHsvColorGate(pixels: IntArray, label: String): Boolean {
        histH.fill(0)
        histS.fill(0)
        histV.fill(0)

        val x0 = tensorWidth / 4
        val x1 = (tensorWidth * 3) / 4
        val y0 = tensorHeight / 4
        val y1 = (tensorHeight * 3) / 4
        var count = 0

        for (y in y0 until y1 step 2) {
            val row = y * tensorWidth
            for (x in x0 until x1 step 2) {
                val p = pixels[row + x]
                Color.RGBToHSV((p shr 16) and 0xFF, (p shr 8) and 0xFF, p and 0xFF, hsvTmp)
                val hBin = hsvTmp[0].toInt().coerceIn(0, 360)
                val sBin = (hsvTmp[1] * 255.0f).toInt().coerceIn(0, 255)
                val vBin = (hsvTmp[2] * 255.0f).toInt().coerceIn(0, 255)
                histH[hBin]++
                histS[sBin]++
                histV[vBin]++
                count++
            }
        }

        if (count == 0) return false
        val hDeg = medianBin(histH, count).toFloat()
        val sat = medianBin(histS, count) / 255.0f
        val valNorm = medianBin(histV, count) / 255.0f

        return when (label) {
            "INR_10" -> (hDeg <= 62f || hDeg >= 320f) && sat >= 0.06f && valNorm in 0.14f..0.90f
            "INR_20" -> (hDeg <= 130f || hDeg >= 330f) && sat >= 0.08f
            "INR_50" -> ((hDeg in 135f..265f) || sat <= 0.25f) && valNorm >= 0.20f
            "INR_100" -> ((hDeg in 175f..325f) || sat <= 0.35f) && valNorm >= 0.20f
            "INR_200" -> (hDeg <= 68f || hDeg >= 330f) && sat >= 0.20f
            "INR_500" -> sat <= 0.35f && valNorm >= 0.22f
            "INR_2000" -> (hDeg >= 260f || hDeg <= 30f) && sat >= 0.12f
            else -> false
        }
    }

    private fun medianBin(hist: IntArray, totalCount: Int): Int {
        val target = totalCount / 2
        var cum = 0
        for (i in hist.indices) {
            cum += hist[i]
            if (cum >= target) return i
        }
        return 0
    }

    private fun evaluateBitmap(
        session: OrtSession,
        env: OrtEnvironment,
        pixels: IntArray
    ): EvalResult {
        floatBuffer.clear()

        val numPixels = tensorWidth * tensorHeight
        for (c in 0..2) {
            val cMean = mean[c]
            val cStd = std[c]
            val shift = when (c) {
                0 -> 16
                1 -> 8
                else -> 0
            }

            for (i in 0 until numPixels) {
                val cVal = ((pixels[i] shr shift) and 0xFF) / 255.0f
                floatBuffer.put((cVal - cMean) / cStd)
            }
        }
        floatBuffer.rewind()

        val inputTensor = OnnxTensor.createTensor(env, floatBuffer, inputShape)
        val inputName = session.inputNames.iterator().next()
        val output = session.run(mapOf(inputName to inputTensor))

        try {
            @Suppress("UNCHECKED_CAST")
            val rawOutput = output[0].value as Array<FloatArray>
            val logits = rawOutput[0]

            var maxLogit = Float.NEGATIVE_INFINITY
            for (l in logits) {
                if (l > maxLogit) maxLogit = l
            }

            var expSum = 0.0f
            val probs = FloatArray(logits.size)
            for (i in logits.indices) {
                probs[i] = exp(logits[i] - maxLogit)
                expSum += probs[i]
            }
            for (i in probs.indices) {
                probs[i] /= (expSum + 1e-7f)
            }

            var topIdx = 0
            var topConf = 0.0f
            var secConf = 0.0f
            for (i in probs.indices) {
                val p = probs[i]
                if (p > topConf) {
                    secConf = topConf
                    topConf = p
                    topIdx = i
                } else if (p > secConf) {
                    secConf = p
                }
            }

            val unkIdx = classNames.indexOf("unknown")
            val unkProb = if (unkIdx in probs.indices) probs[unkIdx] else 0.0f
            val topLabel = if (topIdx < classNames.size) classNames[topIdx] else "unknown"

            return EvalResult(
                topLabel = topLabel,
                topConf = topConf,
                margin = (topConf - secConf).coerceAtLeast(0.0f),
                unknownProb = unkProb
            )
        } finally {
            inputTensor.close()
            output.close()
        }
    }
}
