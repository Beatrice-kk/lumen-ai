package com.subhashh.lumen.ai

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.security.MessageDigest
import java.util.zip.CRC32
import java.util.zip.ZipException
import java.util.zip.ZipFile

@LumenAiEngine
enum class ModelImportProblem { UnknownFile, Size, Checksum, Archive, ReadOrWrite }

@LumenAiEngine
data class ModelImportResult(
    val accepted: Int,
    val rejected: List<Rejection>,
    val ready: Set<ModelPack>,
) {
    data class Rejection(val name: String, val problem: ModelImportProblem)
}

/**
 * Stages each document independently. A ZIP is checked in full before any of its entries are
 * published. Files only go to destinations constructed from the model catalog.
 */
internal class ModelImporter(
    private val models: List<Target>,
    private val temporaryDirectory: File,
) {
    data class Target(val pack: ModelPack, val file: ModelFile, val directory: File) {
        val destination: File get() = File(directory, file.name)
    }

    private data class Staged(val target: Target, val file: File)
    private class Invalid(val problem: ModelImportProblem) : IOException()

    private val byName = models.groupBy { it.file.name.substringAfterLast('/') }
    private val archiveLimit = models.distinctBy { it.destination }.sumOf { it.file.bytes } + (8L shl 20)

    suspend fun import(name: String, open: () -> InputStream): List<Target> {
        val staged = mutableListOf<Staged>()
        try {
            if (name.endsWith(".zip", ignoreCase = true)) {
                open().use { input -> stageArchive(input, staged) }
            } else {
                val candidates = byName[name] ?: throw Invalid(ModelImportProblem.UnknownFile)
                open().use { input -> staged.add(stage(input, candidates)) }
            }
            currentCoroutineContext().ensureActive()
            // Each verified file is published atomically. A storage failure partway through
            // publishing a multi-file ZIP may leave verified files installed for the next attempt.
            for ((target, file) in staged) {
                val destination = target.destination
                val existingMatches = destination.length() == target.file.bytes &&
                    runCatching { ModelDownloader.sha256(destination) == target.file.sha256 }
                        .getOrElse { if (it is CancellationException) throw it else false }
                if (!existingMatches) ModelDownloader.publish(file, destination)
            }
            return staged.map { it.target }
        } finally {
            staged.forEach { it.file.delete() }
        }
    }

    private suspend fun stageArchive(input: InputStream, staged: MutableList<Staged>) {
        temporaryDirectory.mkdirs()
        val archive = File.createTempFile("model-archive-", ".tmp", temporaryDirectory)
        try {
            copy(input, archive, archiveLimit, ModelImportProblem.Archive)
            ZipFile(archive).use { zip ->
                if (zip.size() !in 1..MaxEntries) throw Invalid(ModelImportProblem.Archive)
                val destinations = mutableSetOf<File>()
                val paths = mutableSetOf<String>()
                val entries = zip.entries()
                while (entries.hasMoreElements()) {
                    currentCoroutineContext().ensureActive()
                    val entry = entries.nextElement()
                    val name = entry.name
                    if (!safePath(name) || !paths.add(name)) throw Invalid(ModelImportProblem.Archive)
                    if (entry.isDirectory) {
                        if (entry.size != 0L || zip.getInputStream(entry).use { it.read() } != -1) {
                            throw Invalid(ModelImportProblem.Archive)
                        }
                        continue
                    }
                    val candidates = byName[name.substringAfterLast('/')]
                        ?: throw Invalid(ModelImportProblem.UnknownFile)
                    val sized = candidates.filter { it.file.bytes == entry.size }
                    if (sized.isEmpty()) throw Invalid(ModelImportProblem.Size)
                    val result = zip.getInputStream(entry).use { stage(it, sized, entry.crc) }
                    staged.add(result)
                    if (!destinations.add(result.target.destination)) throw Invalid(ModelImportProblem.Archive)
                }
                if (staged.isEmpty()) throw Invalid(ModelImportProblem.Archive)
            }
        } finally {
            archive.delete()
        }
    }

    private suspend fun stage(input: InputStream, candidates: List<Target>, crc: Long? = null): Staged {
        val digest = MessageDigest.getInstance("SHA-256")
        val crc32 = CRC32()
        // Stage under noBackupFilesDir with the model directories so a rename preserves the
        // normal app-data ownership as well as staying on the same filesystem.
        temporaryDirectory.mkdirs()
        val file = File.createTempFile("model-", ".tmp", temporaryDirectory)
        try {
            val bytes = copy(input, file, candidates.maxOf { it.file.bytes }, ModelImportProblem.Size) { buffer, length ->
                digest.update(buffer, 0, length)
                if (crc != null) crc32.update(buffer, 0, length)
            }
            if (crc != null && crc32.value != crc) throw Invalid(ModelImportProblem.Archive)
            val sizes = candidates.filter { it.file.bytes == bytes }
            if (sizes.isEmpty()) throw Invalid(ModelImportProblem.Size)
            val hash = digest.digest().joinToString("") { "%02x".format(it) }
            val target = sizes.firstOrNull { it.file.sha256 == hash } ?: throw Invalid(ModelImportProblem.Checksum)
            val directory = checkNotNull(target.destination.parentFile)
            if (!directory.isDirectory && !directory.mkdirs()) {
                throw Invalid(ModelImportProblem.ReadOrWrite)
            }
            return Staged(target, file)
        } catch (e: Exception) {
            file.delete()
            throw e
        }
    }

    private suspend fun copy(
        input: InputStream,
        file: File,
        limit: Long,
        problem: ModelImportProblem,
        observe: (ByteArray, Int) -> Unit = { _, _ -> },
    ): Long {
        var bytes = 0L
        file.outputStream().use { output ->
            val buffer = ByteArray(1 shl 18)
            while (true) {
                currentCoroutineContext().ensureActive()
                val length = input.read(buffer)
                if (length < 0) break
                bytes += length
                if (bytes > limit) throw Invalid(problem)
                output.write(buffer, 0, length)
                observe(buffer, length)
            }
        }
        return bytes
    }

    companion object {
        private const val MaxEntries = 128

        fun problem(error: Exception): ModelImportProblem = when (error) {
            is Invalid -> error.problem
            is ZipException -> ModelImportProblem.Archive
            else -> ModelImportProblem.ReadOrWrite
        }

        internal fun safePath(name: String): Boolean =
            name.length in 1..512 && name.none { it == '\\' || it == ':' || it.isISOControl() } &&
                name.removeSuffix("/").split('/').all { it.isNotEmpty() && it != "." && it != ".." }
    }
}
