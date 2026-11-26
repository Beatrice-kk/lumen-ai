package com.subhashh.lumen.ai

import android.util.Log
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.SocketTimeoutException
import java.net.URL
import java.net.UnknownHostException
import java.nio.file.Files
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.nio.file.StandardCopyOption.REPLACE_EXISTING
import java.security.MessageDigest
import javax.net.ssl.SSLException
import kotlin.coroutines.coroutineContext

/** [message] is safe to show and log. Raw exceptions can contain signed CDN URLs. */
class DownloadException(
    message: String,
    val retry: Boolean,
    val checksum: Boolean = false,
    val kind: Kind = Kind.Storage,
    val status: Int? = null,
    val timeout: Boolean = false,
) : IOException(message) {
    enum class Kind { Dns, Connect, Headers, Tls, Read, Http, Redirect, Range, Length, Checksum, Storage, Schedule }
}

/** Fetches pinned files via bounded, resumable transfers and publishes only verified content. */
@LumenAiEngine
class ModelDownloader(
    private val files: List<ModelFile>,
    private val url: (ModelFile) -> String,
    private val dir: File,
    private val token: String?,
    private val open: (URL) -> HttpURLConnection = { it.openConnection() as HttpURLConnection },
    private val onRead: (Int) -> Unit = {},
) {
    suspend fun run(base: Long = 0, total: Long = files.sumOf { it.bytes }, onProgress: (done: Long, total: Long) -> Unit) = withContext(Dispatchers.IO) {
        var finished = base
        for (file in files) {
            coroutineContext.ensureActive()
            val dest = File(dir, file.name)
            if (dest.length() != file.bytes) {
                val part = File(dir, file.name + ".part")
                part.parentFile?.mkdirs()
                val offset = finished
                try {
                    fetch(URL(url(file)), file, part) { got -> onProgress(offset + got, total) }
                    if (sha256(part) != file.sha256) {
                        part.delete()
                        throw DownloadException("Model checksum mismatch", true, checksum = true, kind = DownloadException.Kind.Checksum)
                    }
                    coroutineContext.ensureActive()
                    publish(part, dest)
                } catch (e: DownloadException) {
                    coroutineContext.ensureActive()
                    Log.w(Tag, "file=${file.name} failure=${e.kind} status=${e.status ?: "-"} retry=${e.retry}")
                    throw e
                } catch (e: IOException) {
                    coroutineContext.ensureActive()
                    Log.w(Tag, "file=${file.name} failure=Storage error=${e.javaClass.simpleName}")
                    throw DownloadException("Couldn't save model file", false)
                }
            }
            finished += file.bytes
            onProgress(finished, total)
        }
    }

    private suspend fun fetch(initial: URL, file: ModelFile, part: File, onBytes: (Long) -> Unit) = coroutineScope {
        val expected = file.bytes
        var have = part.length().takeIf { it <= expected } ?: run { part.delete(); 0L }
        if (have == expected) return@coroutineScope
        var target = initial
        repeat(MaxRedirects + 1) { hop ->
            coroutineContext.ensureActive()
            if (target.protocol != "https" || target.userInfo != null || target.host.isBlank()) {
                throw DownloadException("Unsafe model download redirect", false, kind = DownloadException.Kind.Redirect)
            }
            // Catalog paths contain only public repository names, pinned revisions and file names.
            // Never log Location, CDN paths, query strings, user-entered mirror paths or throwable messages.
            Log.i(Tag, "request host=${target.host} file=${file.name} hop=$hop offset=$have")
            val connection = networkCall(target, DownloadException.Kind.Connect) { open(target) }
            val disconnectOnCancel = launch(start = CoroutineStart.UNDISPATCHED) {
                try {
                    awaitCancellation()
                } finally {
                    // A blocked socket should release the writer lock when a transfer is replaced.
                    connection.disconnect()
                }
            }
            try {
                connection.instanceFollowRedirects = false
                connection.connectTimeout = 30_000
                connection.readTimeout = 60_000
                connection.setRequestProperty("User-Agent", "Lumen")
                connection.setRequestProperty("Accept-Encoding", "identity")
                if (initial.host == OfficialHost && target.host == OfficialHost && target.port in listOf(-1, 443)) {
                    token?.let { connection.setRequestProperty("Authorization", "Bearer $it") }
                }
                if (have > 0) connection.setRequestProperty("Range", "bytes=$have-")
                networkCall(target, DownloadException.Kind.Connect) { connection.connect() }
                val code = networkCall(target, DownloadException.Kind.Headers) { connection.responseCode }
                Log.i(Tag, "response host=${target.host} hop=$hop http=$code")
                when (code) {
                    301, 302, 303, 307, 308 -> {
                        val location = connection.getHeaderField("Location")
                            ?: throw DownloadException("Redirect without a destination", false, kind = DownloadException.Kind.Redirect)
                        target = try {
                            URL(target, location)
                        } catch (_: IOException) {
                            throw DownloadException("Invalid redirect destination", false, kind = DownloadException.Kind.Redirect)
                        }
                        return@repeat
                    }
                    HttpURLConnection.HTTP_PARTIAL -> {
                        if (have == 0L || !validRange(connection.getHeaderField("Content-Range"), have, expected)) {
                            part.delete()
                            throw DownloadException("Server returned an incompatible byte range", true, kind = DownloadException.Kind.Range)
                        }
                    }
                    HttpURLConnection.HTTP_OK -> have = 0
                    416 -> {
                        part.delete()
                        throw DownloadException("Server rejected the byte range", true, kind = DownloadException.Kind.Range, status = code)
                    }
                    else -> throw DownloadException("Server returned HTTP $code", code >= 500 || code == 429 || code == 408, kind = DownloadException.Kind.Http, status = code)
                }
                val length = connection.contentLengthLong
                if (length >= 0 && length != expected - have) {
                    throw DownloadException("Server returned a file of the wrong size", false, kind = DownloadException.Kind.Length)
                }
                val input = networkCall(target, DownloadException.Kind.Read) { connection.inputStream }
                try {
                    FileOutputStream(part, have > 0).use { output ->
                        val buffer = ByteArray(1 shl 18)
                        var lastReport = have
                        while (true) {
                            coroutineContext.ensureActive()
                            val n = networkCall(target, DownloadException.Kind.Read) { input.read(buffer) }
                            if (n < 0) break
                            if (have + n > expected) {
                                throw DownloadException("Response exceeds expected model size", false, kind = DownloadException.Kind.Length)
                            }
                            output.write(buffer, 0, n)
                            have += n
                            onRead(n)
                            if (have - lastReport >= ReportEvery) {
                                lastReport = have
                                onBytes(have)
                            }
                        }
                    }
                } finally {
                    runCatching { input.close() }
                }
                onBytes(have)
                if (have != expected) throw DownloadException("Download ended before the expected size", true, kind = DownloadException.Kind.Length)
                Log.i(Tag, "body completed file=${file.name} bytes=$have")
                return@coroutineScope
            } finally {
                disconnectOnCancel.cancel()
                connection.disconnect()
            }
        }
        throw DownloadException("Too many model download redirects", false, kind = DownloadException.Kind.Redirect)
    }

    private inline fun <T> networkCall(target: URL, stage: DownloadException.Kind, action: () -> T): T = try {
        action()
    } catch (e: IOException) {
        val kind = when (e) {
            is UnknownHostException -> DownloadException.Kind.Dns
            is SSLException -> DownloadException.Kind.Tls
            else -> stage
        }
        val timeout = e is SocketTimeoutException
        val detail = if (timeout) "timeout" else "error"
        val causes = generateSequence<Throwable>(e) { it.cause }.take(4).joinToString("/") { it.javaClass.simpleName }
        Log.w(Tag, "transport host=${target.host} stage=$stage reason=$kind detail=$detail exceptions=$causes")
        throw DownloadException("$kind $detail (${e.javaClass.simpleName})", kind != DownloadException.Kind.Tls, kind = kind, timeout = timeout)
    }

    internal companion object {
        const val Tag = "LumenModelTransfer"
        const val OfficialHost = "huggingface.co"
        const val ReportEvery = 1L shl 20
        private const val MaxRedirects = 8

        fun validRange(header: String?, have: Long, expected: Long): Boolean =
            header == "bytes $have-${expected - 1}/$expected"

        fun publish(staged: File, destination: File) {
            Files.move(staged.toPath(), destination.toPath(), ATOMIC_MOVE, REPLACE_EXISTING)
        }

        suspend fun sha256(file: File): String {
            val digest = MessageDigest.getInstance("SHA-256")
            file.inputStream().use { input ->
                val buffer = ByteArray(1 shl 18)
                while (true) {
                    coroutineContext.ensureActive()
                    val n = input.read(buffer)
                    if (n < 0) break
                    digest.update(buffer, 0, n)
                }
            }
            return digest.digest().joinToString("") { "%02x".format(it) }
        }
    }
}
