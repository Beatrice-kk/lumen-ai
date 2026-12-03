package com.subhashh.lumen.ai

import android.app.job.JobInfo
import android.app.job.JobScheduler
import android.content.ComponentName
import android.content.Context
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.os.Build
import androidx.work.Constraints
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.sync.Mutex
import java.io.File

/** A Smart Features part that downloads, updates and is removed on its own from Settings. */
enum class ModelPack(val id: String, val label: String) {
    Search("search", "Smart Search"),
    Text("text", "Text Reading"),
    Faces("faces", "Faces"),
    Subtitles("subtitles", "Subtitles"),
    Cutout("cutout", "Cutout"),
}

sealed interface DownloadState {
    data object Idle : DownloadState
    /** Scheduled; waiting for a network (Wi-Fi, if that's required). */
    data object Waiting : DownloadState
    /** [pack]'s files, [done] of [total] bytes; the rest of the queue follows. */
    data class Running(val pack: ModelPack, val done: Long, val total: Long) : DownloadState
    data class Failed(val pack: ModelPack, val message: String) : DownloadState
}

/**
 * Starts, tracks and cancels model downloads. Each [ModelPack] is asked for on its own; a single
 * transfer works through the queue ([AiState.modelQueue]) one pack after another. The transfer
 * runs in a user-initiated data transfer job on Android 14+ (exempt from job quotas, survives
 * leaving the app), and in a WorkManager foreground worker on Android 11–13. Both call [run].
 */
@LumenAiEngine
object ModelDownloads {
    private val mutableState = MutableStateFlow<DownloadState>(DownloadState.Idle)
    val state: StateFlow<DownloadState> = mutableState.asStateFlow()

    internal val fileLock = Mutex()
    private val packLocks = ModelPack.entries.associateWith { java.util.concurrent.locks.ReentrantLock() }
    private val generations = ModelPack.entries.associateWith { 0L }.toMutableMap()

    internal fun lockPacks(packs: Collection<ModelPack>): () -> Unit {
        val locks = packs.distinct().sortedBy { it.ordinal }.map { packLocks.getValue(it) }
        locks.forEach { it.lock() }
        return { locks.asReversed().forEach { it.unlock() } }
    }

    internal fun packGenerations(): Map<ModelPack, Long> {
        val unlock = lockPacks(ModelPack.entries)
        return try { generations.toMap() } finally { unlock() }
    }

    internal fun lockUnchanged(packs: List<ModelPack>, snapshot: Map<ModelPack, Long>): () -> Unit {
        val unlock = lockPacks(packs)
        if (packs.any { generations[it] != snapshot[it] }) {
            unlock()
            throw CancellationException("Pack removed during import")
        }
        return unlock
    }

    internal inline fun <T> withPackLock(pack: ModelPack, action: () -> T): T {
        val unlock = lockPacks(listOf(pack))
        return try { action() } finally { unlock() }
    }
    private val mutableFileChanges = MutableStateFlow(0)
    val fileChanges: StateFlow<Int> = mutableFileChanges.asStateFlow()

    internal fun filesChanged() {
        mutableFileChanges.update { it + 1 }
    }

    /** The tier chosen in Settings: the one downloads fetch. */
    fun model(context: Context) = ModelCatalog.byId(LumenAi.host.settings.searchModelId)

    /** The search tier whose files are on the phone, if any (normally at most one). */
    fun installed(context: Context): AiModel? =
        model(context).takeIf { it.installed(context) } ?: ModelCatalog.all.firstOrNull { it.installed(context) }

    /** A pack's files: (files, their URLs, the folder they go in). */
    private class Part(val files: List<ModelFile>, val url: (ModelFile) -> String, val dir: File)

    private fun part(context: Context, pack: ModelPack): Part = when (pack) {
        ModelPack.Search -> model(context).let { m ->
            val npu = Npu.imageFiles(context, m).orEmpty()
            Part(m.files(context), { if (it in npu) NpuModels.url(it) else m.url(it) }, m.dir(context))
        }
        ModelPack.Text -> Part(OcrModel.files, OcrModel::url, OcrModel.dir(context)) + npuFiles(context, pack)
        ModelPack.Faces -> Part(FaceModel.files(context), { FaceModel.url(context, it) }, FaceModel.dir(context))
        ModelPack.Subtitles -> Part(SpeechModel.files, SpeechModel::url, SpeechModel.dir(context))
        ModelPack.Cutout -> Part(CutoutModel.files(context), CutoutModel::url, CutoutModel.dir(context))
    }

    /** Text's detector compiled for this phone's NPU: none without a chip [Npu] supports. */
    private fun npuFiles(context: Context, pack: ModelPack): List<ModelFile> {
        val chip = Npu.chip(context) ?: return emptyList()
        return listOfNotNull(if (pack == ModelPack.Text) NpuModels.textDetector(chip) else null)
    }

    /** [npu]'s files added, fetched from the NPU repo. */
    private operator fun Part.plus(npu: List<ModelFile>): Part =
        if (npu.isEmpty()) this else Part(files + npu, { if (it in npu) NpuModels.url(it) else url(it) }, dir)

    /**
     * Phones that can use the NPU but don't have its files yet (they downloaded before it, or
     * the model changed): fetches them for the packs already on the phone, on Wi-Fi, without
     * asking. Search keeps working meanwhile; it just moves to the NPU when they arrive. Also
     * the standard image model, for a phone that went without it and then failed the NPU check;
     * and the face recognizer this phone uses (faces read before 0.3 move over to it). Cutout
     * likewise: the NPU's model for a phone that has the GPU's, and the GPU's back for a phone
     * whose NPU model stopped loading.
     */
    fun fetchNpuFiles(context: Context) {
        for (pack in listOf(ModelPack.Search, ModelPack.Text, ModelPack.Faces, ModelPack.Cutout)) {
            val had = usable(context, pack) || (pack == ModelPack.Cutout && CutoutModel.needsGpuModel(context))
            if (!had || pack in queue(context)) continue
            val part = part(context, pack)
            val wanted = when (pack) {
                ModelPack.Search -> model(context).let { m -> Npu.imageFiles(context, m) ?: m.files.filter { it.name == m.spec.visualFile } }
                // Waits for the app's question where Accurate would be a bigger download.
                ModelPack.Faces -> if (FaceModel.upgradeToAsk(context)) emptyList() else part.files
                ModelPack.Cutout -> part.files
                else -> npuFiles(context, pack)
            }
            if (wanted.any { File(part.dir, it.name).length() != it.bytes }) start(context, pack, wifiOnly = true)
        }
    }

    /** Each pack's files and folder, for [ModelRepair] to check (Search: every tier on the phone). */
    internal fun downloadedFiles(context: Context): List<Triple<ModelPack, List<ModelFile>, File>> =
        ModelCatalog.all.map { Triple(ModelPack.Search, (it.files + it.files(context)).distinct(), it.dir(context)) } +
            (ModelPack.entries - ModelPack.Search).map { pack -> part(context, pack).let { Triple(pack, it.files, it.dir) } }

    /** Files for this phone and their catalog URLs, with their destination paths. */
    fun fileList(context: Context, pack: ModelPack): List<Pair<String, String>> =
        part(context, pack).let { part -> part.files.map { File(part.dir, it.name).absolutePath to part.url(it) } }

    /** Download size of [pack] (Search: the chosen tier). */
    fun bytes(context: Context, pack: ModelPack): Long = part(context, pack).files.sumOf { it.bytes }

    /** Bytes still to fetch for [pack], counting partial files already on disk. */
    fun remainingBytes(context: Context, pack: ModelPack): Long = part(context, pack).let { remaining(it.files, it.dir) }

    /** [pack] works: its feature can be used, maybe with an older version of its files. */
    fun usable(context: Context, pack: ModelPack): Boolean = when (pack) {
        ModelPack.Search -> installed(context) != null
        ModelPack.Text -> OcrModel.installed(context)
        ModelPack.Faces -> FaceModel.installed(context)
        ModelPack.Subtitles -> SpeechModel.installed(context)
        ModelPack.Cutout -> CutoutModel.installed(context)
    }

    /** Every file of this version of [pack] is in place (Search: the chosen tier). */
    fun complete(context: Context, pack: ModelPack): Boolean = when (pack) {
        ModelPack.Search -> model(context).complete(context)
        ModelPack.Text -> OcrModel.complete(context)
        ModelPack.Faces -> FaceModel.ready(context)
        ModelPack.Subtitles -> SpeechModel.installed(context)
        ModelPack.Cutout -> CutoutModel.complete(context)
    }

    /** Packs asked for and not finished, in order. */
    fun queue(context: Context): List<ModelPack> =
        AiState(context).modelQueue.mapNotNull { id -> ModelPack.entries.firstOrNull { it.id == id } }

    private fun setQueue(context: Context, packs: List<ModelPack>) {
        AiState(context).modelQueue = packs.distinct().map { it.id }
    }

    /**
     * Adds [pack] to the queue and starts the transfer if it isn't going already. Must be called
     * while Lumen is on screen: Android only accepts user-initiated jobs then.
     */
    fun start(context: Context, pack: ModelPack, wifiOnly: Boolean) {
        setQueue(context, queue(context) + pack)
        val s = state.value
        if (s is DownloadState.Running || s is DownloadState.Waiting) return
        schedule(context, wifiOnly)
    }

    private fun schedule(context: Context, wifiOnly: Boolean) {
        mutableState.value = DownloadState.Waiting
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            val network = NetworkRequest.Builder()
                .addCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
                // A request leaves VPNs out unless told otherwise: with one on (the app's traffic goes
                // through it), the download waited for a network that never came, with no sign of it.
                .removeCapability(NetworkCapabilities.NET_CAPABILITY_NOT_VPN)
                .apply { if (wifiOnly) addCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED) }
                .build()
            val job = JobInfo.Builder(JobId, ComponentName(context, ModelDownloadJob::class.java))
                .setUserInitiated(true)
                .setRequiredNetwork(network)
                .setEstimatedNetworkBytes(queue(context).sumOf { remainingBytes(context, it) }, 0)
                .build()
            val result = context.getSystemService(JobScheduler::class.java).schedule(job)
            if (result != JobScheduler.RESULT_SUCCESS) {
                mutableState.value = DownloadState.Failed(queue(context).firstOrNull() ?: ModelPack.Search, "Android didn't start the download")
            }
        } else {
            val request = OneTimeWorkRequestBuilder<ModelDownloadWorker>()
                .setConstraints(
                    Constraints.Builder()
                        .setRequiredNetworkType(if (wifiOnly) NetworkType.UNMETERED else NetworkType.CONNECTED)
                        .build(),
                )
                .build()
            WorkManager.getInstance(context).enqueueUniqueWork(WorkName, ExistingWorkPolicy.KEEP, request)
        }
    }

    /** Android paused the job (network lost, heat); it reruns and resumes by itself. */
    fun paused() {
        mutableState.value = DownloadState.Waiting
    }

    /** Stops every download; parts stay on disk to resume from. */
    fun cancel(context: Context) {
        setQueue(context, emptyList())
        stopTransfer(context)
        mutableState.value = DownloadState.Idle
    }

    /**
     * Takes [pack] out of the queue. If it was downloading, the transfer restarts for the rest
     * (Lumen is on screen: the only time this is called).
     */
    fun cancel(context: Context, pack: ModelPack, wifiOnly: Boolean) {
        val rest = queue(context) - pack
        setQueue(context, rest)
        val s = state.value
        val current = s is DownloadState.Running && s.pack == pack
        if (rest.isEmpty() || current) {
            stopTransfer(context)
            mutableState.value = DownloadState.Idle
            if (rest.isNotEmpty()) schedule(context, wifiOnly)
        } else if (s is DownloadState.Failed && s.pack == pack) {
            mutableState.value = DownloadState.Idle
        }
    }

    private fun stopTransfer(context: Context) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            context.getSystemService(JobScheduler::class.java).cancel(JobId)
        } else {
            WorkManager.getInstance(context).cancelUniqueWork(WorkName)
        }
    }

    /**
     * Removes [pack]'s files and half-downloaded parts, and what was found with them unless
     * [keepData]: the search index, the words read, or people and their names then stay on the
     * phone, unused, and are picked up again when the pack is downloaded (only what changed in
     * the library since is indexed).
     */
    fun delete(context: Context, pack: ModelPack, wifiOnly: Boolean, keepData: Boolean = false) {
        cancel(context, pack, wifiOnly)
        withPackLock(pack) {
        generations[pack] = generations.getValue(pack) + 1
        // The background pass may be using these files; it restarts without them.
        SmartIndex.cancel(context)
        when (pack) {
            ModelPack.Search -> {
                ModelCatalog.all.forEach {
                    it.dir(context).deleteRecursively()
                    if (!keepData) EmbeddingStore.delete(context, it)
                }
                FrameCache.clear(context)
            }
            ModelPack.Text -> {
                OcrModel.dir(context).deleteRecursively()
                if (!keepData) TextStore.delete(context)
            }
            ModelPack.Faces -> {
                FaceModel.dir(context).deleteRecursively()
                if (!keepData) FaceStore.delete(context)
            }
            ModelPack.Subtitles -> SpeechModel.dir(context).deleteRecursively()
            ModelPack.Cutout -> {
                CutoutModel.dir(context).deleteRecursively()
                CutoutModel.gpuCache(context).deleteRecursively()
            }
        }
        SmartIndex.schedule(context)
        filesChanged()
        }
    }

    private fun remaining(files: List<ModelFile>, dir: File): Long = files.sumOf { file ->
        if (File(dir, file.name).length() == file.bytes) 0L
        else file.bytes - File(dir, file.name + ".part").length().coerceAtMost(file.bytes)
    }

    /** What the transfer's notification starts with: the first queued pack, and its progress. */
    fun first(context: Context): Triple<ModelPack, Long, Long>? = queue(context).firstOrNull()?.let { pack ->
        val total = bytes(context, pack)
        Triple(pack, total - remainingBytes(context, pack), total)
    }

    /**
     * Downloads the queue, one pack at a time, each taken off once complete. Returns null when
     * done, else whether to retry later (false: a pack failed for good, the rest were fetched). Cancellation propagates, leaving `.part` files to
     * resume from.
     */
    suspend fun run(context: Context, onProgress: (pack: ModelPack, done: Long, total: Long) -> Unit): Boolean? =
        runQueue(context, onProgress)

    private suspend fun runQueue(context: Context, onProgress: (ModelPack, Long, Long) -> Unit): Boolean? {
        // A mirror (where Hugging Face is blocked, as in China) serves the same files at the same
        // paths; every file is still checked against its SHA-256. The token is Hugging Face's own:
        // never sent to a mirror.
        val mirror = LumenAi.host.settings.modelMirror
        val token = if (mirror == null) HfTokenStore(context).token else null
        var lastPercent = -1L
        var failed: DownloadState.Failed? = null
        while (true) {
            // Re-read each time: packs can be added or cancelled while one downloads.
            val pack = queue(context).firstOrNull() ?: break
            val part = part(context, pack)
            val generation = withPackLock(pack) { generations.getValue(pack) }
            val total = part.files.sumOf { it.bytes }
            val report = { done: Long, all: Long ->
                mutableState.value = DownloadState.Running(pack, done, all)
                // The notification only redraws when the percentage moves.
                val percent = done * 100 / all.coerceAtLeast(1)
                if (percent != lastPercent) {
                    lastPercent = percent
                    onProgress(pack, done, all)
                }
            }
            try {
                ModelDownloader(part.files, { file -> mirrored(part.url(file), mirror) }, part.dir, token) { source, dest ->
                    withPackLock(pack) {
                        if (generations.getValue(pack) != generation) throw CancellationException("Pack removed")
                        source.renameTo(dest)
                    }
                }.run(0, total, report)
            } catch (e: CancellationException) {
                throw e
            } catch (e: DownloadException) {
                // A bad checksum is usually a flaky connection, so it's fetched again, but only a
                // few times: one that never matches means the file itself is wrong.
                val giveUp = e.checksum && AiState(context).checksumFailure(pack.id) >= MaxChecksumTries
                if (e.retry && !giveUp) {
                    mutableState.value = DownloadState.Waiting
                    return true
                }
                // This pack can't be fetched (a checksum or disk problem): the rest still can.
                failed = DownloadState.Failed(pack, e.message.orEmpty())
                AiState(context).clearChecksumFailures()
                setQueue(context, queue(context) - pack)
                continue
            }
            withPackLock(pack) {
            if (generations.getValue(pack) != generation) throw CancellationException("Pack removed")
            if (pack == ModelPack.Search) {
                val model = model(context)
                // Files a newer version no longer uses (Accurate's ONNX image model, before LiteRT);
                // NPU files sit in folders. The standard image model stays until the NPU's
                // has passed its check ([Npu.searchModel] removes it then).
                val wanted = part.files.mapTo(HashSet()) { it.name.substringBefore('/') } + model.spec.visualFile
                model.dir(context).listFiles()?.filter { it.name !in wanted }?.forEach { it.deleteRecursively() }
                // Switching tiers: the old one's files go once the new one is complete. Its index
                // stays (one file per model), so switching back needs only what changed since;
                // Settings → Storage offers to remove it.
                ModelCatalog.all.filter { it != model }.forEach { it.dir(context).deleteRecursively() }
            }
            AiState(context).clearChecksumFailures()
            setQueue(context, queue(context) - pack)
            activate(context, setOf(pack))
            }
        }
        mutableState.value = failed ?: DownloadState.Idle
        return if (failed != null) false else null
    }

    internal fun activate(context: Context, packs: Set<ModelPack>) {
        activateModelPacks(packs, { Cutout.prepare(context) }, { SmartIndex.startNow(context) })
    }

    private const val JobId = 4201
    private const val MaxChecksumTries = 3
    private const val WorkName = "model-download"

    /** [url] from [mirror] instead of Hugging Face (same paths), when one is set. */
    internal fun mirrored(url: String, mirror: String?): String =
        if (mirror == null || !url.startsWith(HuggingFace)) url else mirror.trimEnd('/') + url.removePrefix(HuggingFace)

    private const val HuggingFace = "https://huggingface.co"
}

internal fun activateModelPacks(packs: Set<ModelPack>, prepareCutout: () -> Unit, startIndex: () -> Unit) {
    if (ModelPack.Cutout in packs) prepareCutout()
    if (packs.any { it != ModelPack.Cutout && it != ModelPack.Subtitles }) startIndex()
}
