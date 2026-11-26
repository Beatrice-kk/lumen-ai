package com.subhashh.lumen.ai

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

@OptIn(LumenAiEngine::class)
class ModelDownloadRulesTest {
    @Test fun keepsValidHttpsBaseAndRepositoryPrefix() {
        assertEquals("https://mirror.example:8443/models", ModelDownloadSettings.normalizeBase(" https://mirror.example:8443/models/ "))
        assertEquals("https://hf-mirror.com", ModelDownloadSettings.normalizeBase("https://hf-mirror.com"))
    }

    @Test fun rejectsCredentialsSignedQueryFragmentsAndPlainHttp() {
        listOf(
            "http://mirror.example",
            "https://user:secret@mirror.example",
            "https://mirror.example?token=secret",
            "https://mirror.example/#key",
            "https://mirror.example:99999",
            "//mirror.example",
        ).forEach { assertNull(ModelDownloadSettings.normalizeBase(it)) }
    }

    @Test fun rangeMustMatchExactPartialFileOffsetAndModelSize() {
        assertTrue(ModelDownloader.validRange("bytes 20-99/100", 20, 100))
        assertFalse(ModelDownloader.validRange("bytes 21-99/100", 20, 100))
        assertFalse(ModelDownloader.validRange("bytes 20-99/101", 20, 100))
        assertFalse(ModelDownloader.validRange("bytes 20-97/100", 20, 100))
        assertFalse(ModelDownloader.validRange(null, 20, 100))
    }
}
