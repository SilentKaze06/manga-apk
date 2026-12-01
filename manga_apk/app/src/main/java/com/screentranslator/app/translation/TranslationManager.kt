package com.screentranslator.app.translation

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.widget.Toast
import com.screentranslator.app.data.network.MangaServerClient
import com.screentranslator.app.data.preferences.UserSettings
import com.screentranslator.app.util.NetworkUtils

/** Sends all plain-text translation to the configured server's local Qwen model. */
class TranslationManager(
    private val context: Context,
    initialSettings: UserSettings
) {
    @Volatile private var settings = initialSettings
    private val cache = java.util.Collections.synchronizedMap(
        object : LinkedHashMap<String, String>(100, 0.75f, true) {
            override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, String>?) = size > 300
        }
    )
    private val mainHandler = Handler(Looper.getMainLooper())

    @Synchronized fun updateSettings(settings: UserSettings) {
        if (this.settings.mangaServerUrl != settings.mangaServerUrl ||
            this.settings.mangaServerApiKey != settings.mangaServerApiKey ||
            this.settings.targetLanguage != settings.targetLanguage) cache.clear()
        this.settings = settings
    }

    suspend fun translate(text: String, sourceLang: String?, targetLangCode: String): Result<String> {
        val clean = text.trim()
        if (clean.isBlank()) return Result.success(text)
        val current = settings
        val source = com.screentranslator.app.data.model.MangaSourceLanguage.normalizeToIso(sourceLang) ?: "auto"
        val key = "${current.mangaServerUrl}|$source|$targetLangCode|$clean"
        cache[key]?.let { return Result.success(it) }
        if (!NetworkUtils.isNetworkAvailable(context)) return Result.failure(Exception("Internet aloqasi mavjud emas"))
        if (current.mangaServerUrl.isBlank()) {
            mainHandler.post { Toast.makeText(context, "Qwen tarjimasi uchun Modal/server manzilini sozlang.", Toast.LENGTH_SHORT).show() }
            return Result.failure(Exception("Qwen server manzili sozlanmagan"))
        }
        return MangaServerClient.translateText(current.mangaServerUrl, clean, source, targetLangCode, current.mangaServerApiKey)
            .onSuccess { cache[key] = it }
    }

    fun release() = Unit
}
