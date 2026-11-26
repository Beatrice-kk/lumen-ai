package com.subhashh.lumen.ai

import android.app.job.JobInfo
import android.app.job.JobScheduler
import android.content.ComponentName
import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.net.Uri
import android.os.Build
import android.os.PersistableBundle
import android.os.SystemClock
import android.provider.OpenableColumns
import android.util.Log
import androidx.work.Constraints
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.workDataOf
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileNotFoundException
import java.net.HttpURLConnection
import java.net.URL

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
    data class Running(val pack: ModelPack, val done: Long, val total: Long, val bytesPerSecond: Long = 0) : DownloadState
    data class Failed(
        val pack: ModelPack,
        val message: String,
        val retryScheduled: Boolean = false,
        val kind: DownloadException.Kind? = null,
        val httpStatus: Int? = null,
        val timeout: Boolean = false,
    ) : DownloadState
    data class NetworkUnavailable(val pack: ModelPack) : DownloadState
    data class DirectPaused(val pack: ModelPack) : DownloadState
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

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    internal val files = Mutex()
    private var directTransfer: Job? = null
    private var importing = false
    private val mutableChanges = MutableStateFlow(0)
    val changes: StateFlow<Int> = mutableChanges.asStateFlow()

    internal fun filesChanged() {
        mutableChanges.update { it + 1 }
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

    /** Called from a visible activity for a user-initiated transfer. */
    @Synchronized
    fun start(context: Context, pack: ModelPack, wifiOnly: Boolean) {
        setQueue(context, queue(context) + pack)
        if (importing || state.value is DownloadState.Running || state.value == DownloadState.Waiting) return
        restart(context, wifiOnly)
    }

    /** Applies a new constraint or transport to the existing queue, preserving partial files. */
    @Synchronized
    fun reconfigure(context: Context, wifiOnly: Boolean) {
        if (importing || queue(context).isEmpty()) return
        restart(context, wifiOnly)
    }

    private fun invalidate(context: Context): Long {
        val settings = ModelDownloadSettings(context)
        val generation = settings.generation + 1
        settings.generation = generation
        directTransfer?.cancel()
        directTransfer = null
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            context.getSystemService(JobScheduler::class.java).cancel(JobId)
        } else {
            WorkManager.getInstance(context).cancelUniqueWork(WorkName)
        }
        return generation
    }

    private fun restart(context: Context, wifiOnly: Boolean) {
        val generation = invalidate(context)
        val app = context.applicationContext
        val pack = queue(app).firstOrNull() ?: run {
            mutableState.value = DownloadState.Idle
            return
        }
        mutableState.value = DownloadState.Waiting
        val settings = ModelDownloadSettings(app)
        Log.i(ModelDownloader.Tag, "schedule generation=$generation direct=${settings.direct} wifiOnly=$wifiOnly source=${settings.source} pack=${pack.id}")
        if (settings.direct) {
            directTransfer = scope.launch {
                val connectivity = app.getSystemService(ConnectivityManager::class.java)
                val active = connectivity.activeNetwork
                val caps = connectivity.getNetworkCapabilities(active)
                if (caps?.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) != true ||
                    wifiOnly && !caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)
                ) {
                    update(app, generation) { mutableState.value = DownloadState.NetworkUnavailable(pack) }
                    return@launch
                }
                runScheduled(app, generation, if (wifiOnly) active else null, automaticRetry = false) { _, _, _ -> }
            }
            return
        }

        val network = NetworkRequest.Builder()
            .addCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
            .removeCapability(NetworkCapabilities.NET_CAPABILITY_NOT_VPN)
            .apply { if (wifiOnly) addTransportType(NetworkCapabilities.TRANSPORT_WIFI) }
            .build()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            val job = JobInfo.Builder(JobId, ComponentName(app, ModelDownloadJob::class.java))
                .setUserInitiated(true)
                .setRequiredNetwork(network)
                .setExtras(PersistableBundle().apply { putLong(GenerationKey, generation) })
                .setEstimatedNetworkBytes(queue(app).sumOf { remainingBytes(app, it) }, 0)
                .build()
            val started = try {
                app.getSystemService(JobScheduler::class.java).schedule(job) == JobScheduler.RESULT_SUCCESS
            } catch (e: RuntimeException) {
                Log.w(ModelDownloader.Tag, "schedule error=${e.javaClass.simpleName}")
                false
            }
            if (!started) mutableState.value = DownloadState.Failed(
                pack, "Android didn't start the download", kind = DownloadException.Kind.Schedule,
            )
        } else {
            val request = OneTimeWorkRequestBuilder<ModelDownloadWorker>()
                .setConstraints(Constraints.Builder().setRequiredNetworkRequest(
                    network, if (wifiOnly) NetworkType.UNMETERED else NetworkType.CONNECTED,
                ).build())
                .setInputData(workDataOf(GenerationKey to generation))
                .build()
            WorkManager.getInstance(app).enqueueUniqueWork(WorkName, ExistingWorkPolicy.REPLACE, request)
        }
    }

    @Synchronized
    fun stopDirect(context: Context) {
        if (directTransfer?.isActive != true) return
        invalidate(context)
        val pack = queue(context).firstOrNull()
        mutableState.value = if (pack == null) DownloadState.Idle else DownloadState.DirectPaused(pack)
    }

    internal fun current(context: Context, generation: Long): Boolean =
        ModelDownloadSettings(context).generation == generation

    @Synchronized
    private fun update(context: Context, generation: Long, block: () -> Unit): Boolean {
        if (!current(context, generation)) return false
        block()
        return true
    }

    internal fun paused(context: Context, generation: Long) {
        update(context, generation) {
            if (state.value !is DownloadState.Failed && queue(context).isNotEmpty()) {
                mutableState.value = DownloadState.Waiting
            }
        }
    }

    /** Stops every download; parts stay on disk to resume from. */
    @Synchronized
    fun cancel(context: Context) {
        setQueue(context, emptyList())
        invalidate(context)
        mutableState.value = DownloadState.Idle
    }

    @Synchronized
    fun cancel(context: Context, pack: ModelPack, wifiOnly: Boolean) {
        val old = queue(context)
        val rest = old - pack
        setQueue(context, rest)
        if (!importing && (old.firstOrNull() == pack || rest.isEmpty())) {
            restart(context, wifiOnly)
        }
    }

    /** Removes one pack. Serialize file changes with transfers, imports and repair. */
    fun delete(context: Context, pack: ModelPack, wifiOnly: Boolean) {
        val app = context.applicationContext
        cancel(app, pack, wifiOnly)
        scope.launch {
            files.withLock {
                withContext(Dispatchers.IO) {
                    SmartIndex.cancel(app)
                    when (pack) {
                        ModelPack.Search -> {
                            ModelCatalog.all.forEach {
                                it.dir(app).deleteRecursively()
                                EmbeddingStore.delete(app, it)
                            }
                            FrameCache.clear(app)
                        }
                        ModelPack.Text -> {
                            OcrModel.dir(app).deleteRecursively()
                            TextStore.delete(app)
                        }
                        ModelPack.Faces -> {
                            FaceModel.dir(app).deleteRecursively()
                            FaceStore.delete(app)
                        }
                        ModelPack.Subtitles -> SpeechModel.dir(app).deleteRecursively()
                        ModelPack.Cutout -> {
                            CutoutModel.dir(app).deleteRecursively()
                            CutoutModel.gpuCache(app).deleteRecursively()
                        }
                    }
                    SmartIndex.schedule(app)
                }
            }
            filesChanged()
        }
    }

    /** The caller holds temporary SAF read access to each URI. */
    suspend fun importDocuments(context: Context, documents: List<Uri>, wifiOnly: Boolean): ModelImportResult =
        withContext(Dispatchers.Main.immediate) {
            val app = context.applicationContext
            synchronized(this@ModelDownloads) {
                check(!importing)
                importing = true
                invalidate(app)
                mutableState.value = DownloadState.Idle
            }
            try {
                files.withLock {
                    withContext(Dispatchers.IO) {
                        val catalog = downloadedFiles(app).flatMap { (pack, fileList, dir) ->
                            fileList.map { ModelImporter.Target(pack, it, dir) }
                        }
                        val staging = File(app.noBackupFilesDir, "model-import-staging")
                        // A killed process may leave its staging files behind. Only this lock's
                        // import operation owns this directory.
                        staging.listFiles()?.filter { it.isFile && it.name.endsWith(".tmp") }?.forEach(File::delete)
                        val importer = ModelImporter(catalog, staging)
                        val accepted = mutableSetOf<ModelImporter.Target>()
                        val rejected = mutableListOf<ModelImportResult.Rejection>()
                        val resolver = app.contentResolver
                        for (uri in documents.distinct()) {
                            var name = "?"
                            try {
                                name = resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use {
                                    if (it.moveToFirst()) it.getString(0) else null
                                } ?: throw FileNotFoundException()
                                accepted += importer.import(name) { resolver.openInputStream(uri) ?: throw FileNotFoundException() }
                            } catch (e: CancellationException) {
                                throw e
                            } catch (e: Exception) {
                                val problem = ModelImporter.problem(e)
                                Log.i(ModelDownloader.Tag, "import rejected reason=$problem")
                                rejected += ModelImportResult.Rejection(name.take(120), problem)
                            }
                        }
                        val ready = accepted.filter { target ->
                            when (target.pack) {
                                ModelPack.Search -> ModelCatalog.all.any { it.dir(app) == target.directory && it.installed(app) }
                                ModelPack.Faces -> FaceModel.ready(app)
                                else -> usable(app, target.pack)
                            }
                        }.mapTo(mutableSetOf()) { it.pack }
                        for (pack in ready) activate(app, pack)
                        synchronized(this@ModelDownloads) {
                            val satisfied = ready.filter { it != ModelPack.Search || model(app).installed(app) }
                            setQueue(app, queue(app) - satisfied.toSet())
                        }
                        Log.i(ModelDownloader.Tag, "import accepted=${accepted.size} rejected=${rejected.size} ready=${ready.joinToString { it.id }}")
                        ModelImportResult(accepted.size, rejected, ready)
                    }
                }
            } finally {
                synchronized(this@ModelDownloads) {
                    importing = false
                    filesChanged()
                    if (queue(app).isNotEmpty()) restart(app, wifiOnly)
                }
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

    suspend fun run(context: Context, onProgress: (pack: ModelPack, done: Long, total: Long) -> Unit): Boolean? =
        runScheduled(context, ModelDownloadSettings(context).generation, null, onProgress = onProgress)

    /** One writer at a time. A stale worker cannot publish state or consume the new queue. */
    internal suspend fun runScheduled(
        context: Context,
        generation: Long,
        network: Network?,
        automaticRetry: Boolean = true,
        onTransferred: (Long) -> Unit = {},
        onProgress: (pack: ModelPack, done: Long, total: Long) -> Unit,
    ): Boolean? = withContext(Dispatchers.IO) {
        files.withLock {
            if (!current(context, generation)) return@withLock null
            runQueue(context, generation, network, automaticRetry, onTransferred, onProgress)
        }
    }

    private suspend fun runQueue(
        context: Context,
        generation: Long,
        network: Network?,
        automaticRetry: Boolean,
        onTransferred: (Long) -> Unit,
        onProgress: (ModelPack, Long, Long) -> Unit,
    ): Boolean? {
        val settings = ModelDownloadSettings(context)
        val base = settings.base()
        val token = if (settings.source == ModelDownloadSettings.Source.Official) HfTokenStore(context).token else null
        val open: (URL) -> HttpURLConnection = { url ->
            (if (network == null) url.openConnection() else network.openConnection(url)) as HttpURLConnection
        }
        Log.i(ModelDownloader.Tag, "run generation=$generation boundNetwork=${network != null} retry=$automaticRetry source=${settings.source}")
        var failed: DownloadState.Failed? = null
        var transferred = 0L
        while (current(context, generation)) {
            currentCoroutineContext().ensureActive()
            val pack = queue(context).firstOrNull() ?: break
            val part = part(context, pack)
            val total = part.files.sumOf { it.bytes }
            var lastPercent = -1L
            var bytesRead = 0L
            var lastRead = 0L
            var speed = 0L
            var sampled = SystemClock.elapsedRealtime()
            val report = { done: Long, all: Long ->
                val now = SystemClock.elapsedRealtime()
                val elapsed = now - sampled
                if (elapsed >= 500) {
                    speed = (bytesRead - lastRead) * 1000 / elapsed
                    lastRead = bytesRead
                    sampled = now
                }
                if (update(context, generation) { mutableState.value = DownloadState.Running(pack, done, all, speed) }) {
                    val percent = done * 100 / all.coerceAtLeast(1)
                    if (percent != lastPercent) {
                        lastPercent = percent
                        onProgress(pack, done, all)
                        onTransferred(transferred + bytesRead)
                    }
                }
                Unit
            }
            report(total - remaining(part.files, part.dir), total)
            try {
                ModelDownloader(part.files, { file ->
                    val path = URL(part.url(file)).path
                    Log.i(ModelDownloader.Tag, "catalog source=${settings.source} path=$path")
                    base + path
                }, part.dir, token, open) { bytesRead += it }.run(0, total, report)
                onTransferred(transferred + bytesRead)
            } catch (e: DownloadException) {
                currentCoroutineContext().ensureActive()
                var retry = false
                if (!update(context, generation) {
                    val giveUp = e.checksum && AiState(context).checksumFailure(pack.id) >= MaxChecksumTries
                    retry = e.retry && !giveUp && automaticRetry
                    val failure = DownloadState.Failed(pack, e.message.orEmpty(), retry, e.kind, e.status, e.timeout)
                    failed = failure
                    if (retry || !automaticRetry) {
                        mutableState.value = failure
                    } else {
                        AiState(context).clearChecksumFailures()
                        setQueue(context, queue(context) - pack)
                    }
                }) return null
                if (retry || !automaticRetry) return retry
                transferred += bytesRead
                continue
            }

            transferred += bytesRead
            currentCoroutineContext().ensureActive()
            if (!current(context, generation)) return null
            if (pack == ModelPack.Search) {
                val completed = ModelCatalog.all.firstOrNull { it.dir(context) == part.dir }
                // Tiers can be switched while a transfer finishes. Only replace the old one if
                // the new files still represent the tier the user requested.
                if (completed != null && completed == model(context)) {
                    val wanted = part.files.mapTo(HashSet()) { it.name.substringBefore('/') } + completed.spec.visualFile
                    part.dir.listFiles()?.filter { it.name !in wanted }?.forEach { it.deleteRecursively() }
                    ModelCatalog.all.filter { it != completed }.forEach {
                        it.dir(context).deleteRecursively()
                        EmbeddingStore.delete(context, it)
                    }
                }
            }
            if (!update(context, generation) {
                AiState(context).clearChecksumFailures()
                setQueue(context, queue(context) - pack)
            }) return null
            filesChanged()
            activate(context, pack)
        }
        update(context, generation) { mutableState.value = failed ?: DownloadState.Idle }
        return if (failed != null) false else null
    }

    private fun activate(context: Context, pack: ModelPack) {
        when (pack) {
            ModelPack.Cutout -> Cutout.prepare(context)
            ModelPack.Subtitles -> Unit
            else -> SmartIndex.startNow(context)
        }
    }

    internal const val GenerationKey = "lumen_model_generation"
    private const val JobId = 4201
    private const val MaxChecksumTries = 3
    private const val WorkName = "model-download"
}
