package com.subhashh.lumen.ai

import android.content.Context
import androidx.core.content.edit
import java.net.URI

/** Persisted independently of model versions and the system's transfer queue. */
@LumenAiEngine
class ModelDownloadSettings(context: Context) {
    private val prefs = context.applicationContext.getSharedPreferences("lumen_ai_model_download", Context.MODE_PRIVATE)

    enum class Source { Official, Mirror, Custom }

    var source: Source
        get() = Source.entries.firstOrNull { it.name == prefs.getString("source", null) } ?: Source.Official
        set(value) = prefs.edit { putString("source", value.name) }

    var customBase: String
        get() = prefs.getString("base", "").orEmpty()
        set(value) = prefs.edit { putString("base", normalizeBase(value) ?: "") }

    var direct: Boolean
        get() = prefs.getBoolean("direct", false)
        set(value) = prefs.edit { putBoolean("direct", value) }

    internal fun base(): String = when (source) {
        Source.Official -> Official
        Source.Mirror -> Mirror
        Source.Custom -> normalizeBase(customBase) ?: Official
    }

    internal var generation: Long
        get() = prefs.getLong("generation", 0)
        set(value) = prefs.edit { putLong("generation", value) }

    companion object {
        const val Official = "https://huggingface.co"
        const val Mirror = "https://hf-mirror.com"

        fun normalizeBase(value: String): String? {
            val parsed = runCatching { URI(value.trim().trimEnd('/')) }.getOrNull() ?: return null
            if (parsed.scheme != "https" || parsed.host.isNullOrBlank() ||
                parsed.rawUserInfo != null || parsed.rawQuery != null || parsed.rawFragment != null ||
                parsed.port !in -1..65535
            ) return null
            return parsed.toASCIIString()
        }
    }
}
