package com.currency.detector

import android.content.Context
import android.graphics.Bitmap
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

/**
 * Stage 2 Color-Aware Deep Neural Classifier running on-device via ONNX Runtime.
 *
 * Preprocesses upright CameraX RGB frames to 224x224 with full color channels
 * and [-1, 1] normalization, matching the Teachable Machine MobileNetV2 export.
 * Accurately recognizes: ₹10, ₹20, ₹50, ₹100, ₹200, ₹500, ₹2000.
 */
class CurrencyAnalyzer(
    context: Context,
    private val onResult: (detectedNotes: List<String>, topConfidence: Float, fps: Double, latencyMs: Long) -> Unit
) : ImageAnalysis.Analyzer {

    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private var classNames: List<String> = listOf("INR_10", "INR_20", "INR_50", "INR_100", "INR_200", "INR_500", "INR_2000", "unknown")

    private var frameCount = 0
    private var lastFpsTimestamp = System.currentTimeMillis()
    private var currentFps = 0.0

    // Pre-allocated reusable buffers to avoid GC pressure
    private val tensorWidth = 224
    private val tensorHeight = 224
    private val floatBuffer: FloatBuffer = FloatBuffer.allocate(1 * 3 * tensorHeight * tensorWidth)
    private val pixelArray = IntArray(tensorWidth * tensorHeight)
    private val inputShape = longArrayOf(1, 3, tensorHeight.toLong(), tensorWidth.toLong())

    // Teachable Machine [-1, 1] normalization constants: (cVal - 0.5) / 0.5 == cVal * 2 - 1
    private val mean = floatArrayOf(0.5f, 0.5f, 0.5f)
    private val std = floatArrayOf(0.5f, 0.5f, 0.5f)

    init {
        try {
            ortEnv = OrtEnvironment.getEnvironment()

            // Load ONNX model bytes from APK assets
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

            // Load classes.json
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

        try {
            val session = ortSession
            val env = ortEnv

            if (session != null && env != null) {
                // 1. Convert ImageProxy to true RGB Bitmap
                val baseBitmap = image.toBitmap()

                // 2. Rotate to upright orientation based on device sensor orientation
                val rotationDegrees = image.imageInfo.rotationDegrees
                val uprightBitmap = if (rotationDegrees != 0) {
                    val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
                    Bitmap.createBitmap(baseBitmap, 0, 0, baseBitmap.width, baseBitmap.height, matrix, true).also {
                        if (it != baseBitmap) baseBitmap.recycle()
                    }
                } else {
                    baseBitmap
                }

                val bw = uprightBitmap.width
                val bh = uprightBitmap.height

                // 3. Center crop to 2:1 aspect ratio banknote window
                val cropW: Int
                val cropH: Int
                if (bw < bh) {
                    // Portrait mode: Banknote is held horizontally across screen
                    cropW = (bw * 0.90f).toInt()
                    cropH = (cropW / 2).coerceAtMost((bh * 0.55f).toInt())
                } else {
                    // Landscape mode
                    cropH = (bh * 0.85f).toInt()
                    cropW = (cropH * 2).coerceAtMost((bw * 0.95f).toInt())
                }

                val cropX = (bw - cropW) / 2
                val cropY = (bh - cropH) / 2

                val crop = Bitmap.createBitmap(uprightBitmap, cropX, cropY, cropW, cropH)
                if (crop != uprightBitmap) uprightBitmap.recycle()

                // 4. Resize to canonical model resolution: 256x128 (width x height)
                val scaled = Bitmap.createScaledBitmap(crop, tensorWidth, tensorHeight, true)
                if (scaled != crop) crop.recycle()

                // 5. Texture density check to ignore plain walls, blank paper, and skin
                scaled.getPixels(pixelArray, 0, tensorWidth, 0, 0, tensorWidth, tensorHeight)

                var edgeDiffSum = 0L
                val step = 4
                for (y in 0 until tensorHeight - step step step) {
                    val r1 = y * tensorWidth
                    val r2 = (y + step) * tensorWidth
                    for (x in 0 until tensorWidth - step step step) {
                        val p1 = (pixelArray[r1 + x] shr 8) and 0xFF
                        val p2 = (pixelArray[r1 + x + step] shr 8) and 0xFF
                        val p3 = (pixelArray[r2 + x] shr 8) and 0xFF
                        edgeDiffSum += abs(p2 - p1) + abs(p3 - p1)
                    }
                }
                val avgEdge = edgeDiffSum.toFloat() / ((tensorHeight / step) * (tensorWidth / step))

                if (avgEdge >= 6.0f) {
                    // 6. Run ONNX inference on upright RGB crop
                    val result = evaluateBitmap(session, env, pixelArray)
                    var topLabel = result.first
                    var topConf = result.second

                    // If not confident in horizontal, test vertical orientation (if note held vertically)
                    if (topConf < 0.65f) {
                        val rotMatrix = Matrix().apply { postRotate(90f) }
                        val rotScaled = Bitmap.createBitmap(scaled, 0, 0, tensorWidth, tensorHeight, rotMatrix, true)
                        val rotFinal = Bitmap.createScaledBitmap(rotScaled, tensorWidth, tensorHeight, true)
                        rotFinal.getPixels(pixelArray, 0, tensorWidth, 0, 0, tensorWidth, tensorHeight)

                        val rotResult = evaluateBitmap(session, env, pixelArray)
                        if (rotResult.second > topConf) {
                            topLabel = rotResult.first
                            topConf = rotResult.second
                        }
                        if (rotScaled != rotFinal) rotScaled.recycle()
                        rotFinal.recycle()
                    }

                    topConfResult = topConf

                    // Confident Indian Rupee detection threshold
                    if (topConf >= 0.70f && topLabel != "unknown" && topLabel.startsWith("INR_")) {
                        val denom = topLabel.removePrefix("INR_")
                        detectedNotes.add(denom)
                    }
                }

                scaled.recycle()
            }
        } catch (e: Exception) {
            e.printStackTrace()
        } finally {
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

    private fun evaluateBitmap(
        session: OrtSession,
        env: OrtEnvironment,
        pixels: IntArray
    ): Pair<String, Float> {
        floatBuffer.clear()

        // CHW format: Channel 0 (R), Channel 1 (G), Channel 2 (B) with ImageNet normalization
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

        @Suppress("UNCHECKED_CAST")
        val rawOutput = output[0].value as Array<FloatArray>
        val logits = rawOutput[0]

        // Softmax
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
        for (i in probs.indices) {
            if (probs[i] > topConf) {
                topConf = probs[i]
                topIdx = i
            }
        }

        val topLabel = if (topIdx < classNames.size) classNames[topIdx] else "unknown"

        inputTensor.close()
        output.close()

        return Pair(topLabel, topConf)
    }
}
