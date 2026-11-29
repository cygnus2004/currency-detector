package com.currency.detector

import java.util.ArrayDeque

/**
 * Temporal Consensus Stabilizer for Currency Denominations.
 *
 * Enforces a 5-of-7 frame consensus window to filter camera noise,
 * handles same-note cooldown, minimum switch gap to prevent chatter,
 * and multi-note conflict alerting.
 */
class CurrencyStabilizer(
    private val windowSize: Int = 7,
    private val minHits: Int = 5,
    private val cooldownMillis: Long = 3500L,
    private val minSwitchMillis: Long = 1500L
) {
    private val history = ArrayDeque<String>()
    private var lastSpokenDenom: String? = null
    private var lastSpokenTime: Long = 0L

    data class StabilizationResult(
        val stableDenom: String?,
        val shouldAnnounce: Boolean,
        val isConflict: Boolean,
        val phrase: String
    )

    fun update(detectedNotes: List<String>): StabilizationResult {
        // Multi-note conflict detection
        if (detectedNotes.size > 1) {
            val distinct = detectedNotes.distinct()
            if (distinct.size > 1) {
                history.clear()
                return StabilizationResult(
                    stableDenom = null,
                    shouldAnnounce = true,
                    isConflict = true,
                    phrase = "Multiple notes detected, please show one note at a time."
                )
            }
        }

        val topNote = detectedNotes.firstOrNull() ?: "none"
        if (topNote == "none") {
            history.addLast("none")
            if (history.size > windowSize) history.removeFirst()
            val noneCount = history.count { it == "none" }
            if (noneCount >= 5) {
                lastSpokenDenom = null
            }
            return StabilizationResult(null, false, false, "")
        }
        history.addLast(topNote)
        if (history.size > windowSize) {
            history.removeFirst()
        }

        if (history.isEmpty()) {
            return StabilizationResult(null, false, false, "")
        }

        // Count votes
        val counts = mutableMapOf<String, Int>()
        for (item in history) {
            if (item != "none") {
                counts[item] = counts.getOrDefault(item, 0) + 1
            }
        }

        val dominant = counts.maxByOrNull { it.value }
        if (dominant != null && dominant.value >= minHits) {
            val denom = dominant.key
            val now = System.currentTimeMillis()

            val isNewDenom = (denom != lastSpokenDenom)
            val switchElapsed = (now - lastSpokenTime) >= minSwitchMillis
            val cooldownElapsed = (now - lastSpokenTime) > cooldownMillis

            if ((isNewDenom && switchElapsed) || cooldownElapsed) {
                lastSpokenDenom = denom
                lastSpokenTime = now
                val spokenPhrase = getSpokenPhrase(denom)
                return StabilizationResult(
                    stableDenom = denom,
                    shouldAnnounce = true,
                    isConflict = false,
                    phrase = spokenPhrase
                )
            }

            return StabilizationResult(
                stableDenom = denom,
                shouldAnnounce = false,
                isConflict = false,
                phrase = ""
            )
        }

        return StabilizationResult(null, false, false, "")
    }

    private fun getSpokenPhrase(denom: String): String {
        return when (denom) {
            "10" -> "Ten rupees"
            "20" -> "Twenty rupees"
            "50" -> "Fifty rupees"
            "100" -> "One hundred rupees"
            "200" -> "Two hundred rupees"
            "500" -> "Five hundred rupees"
            "2000" -> "Two thousand rupees"
            else -> "$denom rupees"
        }
    }

    fun reset() {
        history.clear()
        lastSpokenDenom = null
        lastSpokenTime = 0L
    }
}
