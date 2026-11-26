package com.subhashh.lumen.ai

import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayOutputStream
import java.io.File
import java.security.MessageDigest
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

@OptIn(LumenAiEngine::class)
class ModelImporterTest {
    @get:Rule val folder = TemporaryFolder()

    private val detector = byteArrayOf(1, 2, 3, 4)
    private val recognizer = byteArrayOf(9, 8, 7)

    private fun target(name: String, bytes: ByteArray): ModelImporter.Target {
        val hash = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
        return ModelImporter.Target(ModelPack.Faces, ModelFile(name, bytes.size.toLong(), hash), File(folder.root, "faces"))
    }

    private fun importer(vararg targets: ModelImporter.Target) =
        ModelImporter(targets.toList(), File(folder.root, "staging"))

    @Test fun installsOneModelAndKeepsAnIncompletePackPartial() = runBlocking {
        val detect = target("yunet.onnx", detector)
        val recognize = target("edgeface_s.onnx", recognizer)

        assertEquals(listOf(detect), importer(detect, recognize).import("yunet.onnx") { detector.inputStream() })
        assertArrayEquals(detector, detect.destination.readBytes())
        assertFalse(recognize.destination.exists())
        assertTrue(File(folder.root, "staging").listFiles().orEmpty().isEmpty())
    }

    @Test fun corruptFileWithCorrectLengthDoesNotReplaceExistingModel() = runBlocking {
        val detect = target("yunet.onnx", detector)
        val importer = importer(detect)
        importer.import("yunet.onnx") { detector.inputStream() }

        val error = runCatching {
            importer.import("yunet.onnx") { byteArrayOf(0, 2, 3, 4).inputStream() }
        }.exceptionOrNull() as Exception
        assertEquals(ModelImportProblem.Checksum, ModelImporter.problem(error))
        assertArrayEquals(detector, detect.destination.readBytes())
    }

    @Test fun verifiedFileRepairsAnExistingSameLengthCorruption() = runBlocking {
        val detect = target("yunet.onnx", detector)
        detect.destination.parentFile!!.mkdirs()
        detect.destination.writeBytes(byteArrayOf(0, 2, 3, 4))

        importer(detect).import("yunet.onnx") { detector.inputStream() }
        assertArrayEquals(detector, detect.destination.readBytes())
    }

    @Test fun zipWithOriginalModelNamesIsAccepted() = runBlocking {
        val detect = target("yunet.onnx", detector)
        val recognize = target("SM8650/adaface_ir101.tflite", recognizer)
        val zip = archive("faces/yunet.onnx" to detector, "SM8650/adaface_ir101.tflite" to recognizer)

        assertEquals(listOf(detect, recognize), importer(detect, recognize).import("models.ZIP") { zip.inputStream() })
        assertArrayEquals(recognizer, recognize.destination.readBytes())
    }

    @Test fun rejectsEntireZipWhenALaterEntryHasAnUnsafePath() = runBlocking {
        val detect = target("yunet.onnx", detector)
        val zip = archive("faces/yunet.onnx" to detector, "../yunet.onnx" to detector)
        val error = runCatching { importer(detect).import("faces.zip") { zip.inputStream() } }.exceptionOrNull() as Exception

        assertEquals(ModelImportProblem.Archive, ModelImporter.problem(error))
        assertFalse(detect.destination.exists())
        assertFalse(File(folder.root, "yunet.onnx").exists())
    }

    @Test fun rejectsZipWithDuplicateLogicalDestinationOrMissingCentralDirectory() = runBlocking {
        val detect = target("yunet.onnx", detector)
        val importer = importer(detect)
        val valid = archive("yunet.onnx" to detector)
        val duplicate = archive("a/yunet.onnx" to detector, "b/yunet.onnx" to detector)
        for (bad in listOf(duplicate, valid.copyOf(valid.size - 22))) {
            val error = runCatching { importer.import("models.zip") { bad.inputStream() } }.exceptionOrNull() as Exception
            assertEquals(ModelImportProblem.Archive, ModelImporter.problem(error))
            assertFalse(detect.destination.exists())
        }
    }

    @Test fun rejectsFileExceedingCatalogSizeAndUnrecognizedFileName() = runBlocking {
        val detect = target("yunet.onnx", detector)
        val importer = importer(detect)
        val oversized = runCatching {
            importer.import("yunet.onnx") { (detector + detector).inputStream() }
        }.exceptionOrNull() as Exception
        assertEquals(ModelImportProblem.Size, ModelImporter.problem(oversized))
        val unrecognized = runCatching {
            importer.import("notes.txt") { error("The stream should not be opened") }
        }.exceptionOrNull() as Exception
        assertEquals(ModelImportProblem.UnknownFile, ModelImporter.problem(unrecognized))
        assertFalse(detect.destination.exists())
    }

    private fun archive(vararg entries: Pair<String, ByteArray>): ByteArray {
        val result = ByteArrayOutputStream()
        ZipOutputStream(result).use { output ->
            for ((path, content) in entries) {
                output.putNextEntry(ZipEntry(path))
                output.write(content)
                output.closeEntry()
            }
        }
        return result.toByteArray()
    }
}
