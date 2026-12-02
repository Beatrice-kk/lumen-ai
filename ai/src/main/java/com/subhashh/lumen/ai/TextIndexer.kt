package com.subhashh.lumen.ai

import android.content.Context
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.CancellationException
import java.io.File
import kotlinx.coroutines.ensureActive
import kotlin.coroutines.coroutineContext

/**
 * One text-reading pass: brings [TextStore] in line with the library, newest first: photos, then
 * videos. A video is read frame by frame like Smart Search reads it (Video Detail size), but
 * only lines that changed are read again ([TextReader.readChanged]): captions stay up for many
 * frames. Each video keeps its distinct lines once. The last pass of the background job, under
 * the same rules (charging for the backlog, a few new items otherwise, stops when warm).
 */
/** How videos' text is read. 2: exact moments, twice a second for videos up to a minute. */
internal const val TextVideoVersion = 2

@LumenAiEngine
class TextIndexer(private val context: Context) {

    /** Reads at most [limit] photos and videos, only those in [only] when given (items that just arrived). */
    suspend fun run(limit: Int = Int.MAX_VALUE, only: Set<Long>? = null): Indexer.Outcome {
        if (!OcrModel.installed(context)) return Indexer.Outcome.Done
        OcrModel.removeUnused(context)
        val store = TextStore.of(context)
        val library = Indexer.eligible(context)
        // Videos read before 2026-10-24 saw only keyframes (up to 5 s apart in edits) once a
        // second: captions between them were missed. Read them again, once.
        // The version is kept in text.db, with the text it describes, so a restored backup keeps
        // its video text. Stores from before that take it from the old preference; with none
        // (a fresh install, or data cleared before a restore) the text is from the current pass:
        // every video read since 2026-10-24 is.
        val version = store.videoVersion
            ?: (AiState(context).legacyTextVideoVersion ?: TextVideoVersion).also { store.videoVersion = it }
        if (version < TextVideoVersion) {
            store.remove(library.filter { it.isVideo }.map { it.id })
            store.videoVersion = TextVideoVersion
        }
        val known = store.indexed()
        store.remove(known.keys - library.mapTo(HashSet()) { it.id })
        // Photos read before line positions were kept, that have words: read once more, so Live
        // Text has them ready (photos with no words have nothing to show).
        val needLines = store.withTextButNoLines()
        val videos = LumenAi.host.settings.indexVideoText
        val todo = library.filter { (known[it.id] != it.modified || (!it.isVideo && it.id in needLines)) && (only == null || it.id in only) && (videos || !it.isVideo) }
            .sortedWith(compareBy<MediaRef> { it.isVideo }.thenByDescending { it.takenAt })
        val px = LumenAi.host.settings.videoDetailPx
        var finished = library.size - todo.size
        SmartIndex.reportText(context, finished, library.size)
        if (todo.isEmpty()) return Indexer.Outcome.Done

        val power = context.getSystemService(PowerManager::class.java)
        val npu = Npu.textDetector(context)
        val gpu = npu == null && GpuCheck.useGpu(context, GpuCheck.Target(OcrModel.DetId, File(OcrModel.dir(context), OcrModel.DetGpu), OcrModel.DetInputs))
        val processor = if (npu != null) "NPU" else if (gpu) "GPU" else "CPU"
        AiState(context).setProcessor(ModelPack.Text, processor)
        Log.i(Tag, "Reading text with detection on the $processor")
        val streak = Indexer.FailureStreak()
        ModelRepair.loading(context) { TextReader(OcrModel.dir(context), OcrModel.recFile(context), Threads, gpu, npu) }.use { reader ->
            val pace = Pace()
            for ((n, item) in todo.withIndex()) {
                if (n >= limit) return Indexer.Outcome.Partial
                coroutineContext.ensureActive()
                pace.rest()
                if (power.currentThermalStatus >= PowerManager.THERMAL_STATUS_MODERATE) return Indexer.Outcome.TooHot
                val started = SystemClock.elapsedRealtime()
                if (item.isVideo) {
                    val video = runCatching { VideoText.read(context, item, reader, px) }.onFailure {
                        if (it is CancellationException) throw it
                        Log.w(Tag, "Couldn't read ${item.name}", it)
                    }.getOrNull()
                    val lines = video?.lines.orEmpty()
                    store.put(item.id, item.modified, lines.joinToString("\n"))
                    Log.d(Tag, "${item.name.take(40)}: ${item.durationMs / 1000}s video, ${video?.frames ?: 0} frames, " +
                        "${video?.looked ?: 0} looked at, ${video?.read ?: 0} lines read, ${lines.size} kept, ${SystemClock.elapsedRealtime() - started} ms")
                } else {
                    // With where each line is, so Live Text in the viewer has them ready.
                    val bitmap = Indexer.readOrNull(item) { MediaFrames.forReading(context, item, ReadSide) }
                    val read = if (bitmap == null) {
                        null
                    } else {
                        try {
                            Indexer.modelOrNull(item, streak) { LiveText.Result(reader.readLines(bitmap), bitmap.width, bitmap.height) }
                        } finally {
                            bitmap.recycle()
                        } ?: if (streak.tooMany) return Indexer.Outcome.Failing else continue
                    }
                    val lines = read?.lines.orEmpty().map { it.text }
                    store.put(item.id, item.modified, lines.joinToString("\n"))
                    if (read != null) store.putLines(item.id, item.modified, read.width, read.height, LiveText.encode(read.lines))
                    Log.d(Tag, "${item.name.take(40)}: ${lines.size} lines, ${SystemClock.elapsedRealtime() - started} ms")
                }
                SmartIndex.reportText(context, ++finished, library.size)
            }
        }
        return Indexer.Outcome.Done
    }

    private companion object {
        const val Tag = "LumenText"
        /** Same share of the phone as [Indexer]. */
        val Threads = (Runtime.getRuntime().availableProcessors() / 2).coerceIn(1, 4)
        /** Long side photos are read at: chat-sized letters keep ~30 px of height. */
        const val ReadSide = 2048
    }
}
