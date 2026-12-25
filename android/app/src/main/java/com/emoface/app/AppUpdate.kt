package com.emoface.app

/** Pure helpers for the in-app self-update check (unit-tested, no Android deps). */
object AppUpdate {

    /** Release tags are "v" + versionCode (e.g. "v12"); anything else -> null. */
    fun latestVersionCode(tag: String?): Int? =
        tag?.trim()?.trimStart('v', 'V')?.toIntOrNull()

    /** First .apk asset's download URL from (name, url) pairs, or null. */
    fun findApkUrl(assets: List<Pair<String, String>>): String? =
        assets.firstOrNull { it.first.endsWith(".apk", ignoreCase = true) }
            ?.second?.takeIf { it.isNotEmpty() }
}
