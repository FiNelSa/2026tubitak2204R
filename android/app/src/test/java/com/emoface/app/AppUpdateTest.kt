package com.emoface.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class AppUpdateTest {

    @Test fun parsesVersionCodeTags() {
        assertEquals(12, AppUpdate.latestVersionCode("v12"))
        assertEquals(3, AppUpdate.latestVersionCode("V3"))
        assertEquals(2, AppUpdate.latestVersionCode(" 2 "))
    }

    @Test fun rejectsNonVersionCodeTags() {
        assertNull(AppUpdate.latestVersionCode("v1.2.0"))
        assertNull(AppUpdate.latestVersionCode("release-2"))
        assertNull(AppUpdate.latestVersionCode(""))
        assertNull(AppUpdate.latestVersionCode(null))
    }

    @Test fun picksFirstApkAsset() {
        val assets = listOf(
            "notes.txt" to "https://example.com/notes.txt",
            "EmoFace-2.apk" to "https://example.com/EmoFace-2.apk",
            "other.apk" to "https://example.com/other.apk",
        )
        assertEquals("https://example.com/EmoFace-2.apk", AppUpdate.findApkUrl(assets))
    }

    @Test fun apkMatchIsCaseInsensitiveAndUrlMustBeNonEmpty() {
        assertEquals("https://example.com/a.APK",
            AppUpdate.findApkUrl(listOf("a.APK" to "https://example.com/a.APK")))
        assertNull(AppUpdate.findApkUrl(listOf("a.apk" to "")))
        assertNull(AppUpdate.findApkUrl(emptyList()))
    }
}
