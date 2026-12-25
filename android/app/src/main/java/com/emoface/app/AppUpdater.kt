package com.emoface.app

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.provider.Settings
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL

private const val GITHUB_API = "https://api.github.com/repos/FiNelSa/2026tubitak2204R"

/** Updates this app from the latest GitHub release. */
class AppUpdater(
    private val activity: AppCompatActivity,
    private val vm: MainViewModel,
    private val notify: (String) -> Unit,
) {
    private var progressDialog: AlertDialog? = null
    private var progressBar: android.widget.ProgressBar? = null
    private var progressLabel: TextView? = null

    /** Checks the latest GitHub release (tag = "v" + versionCode); if newer,
     *  asks first (showing the release notes), then downloads its APK in the
     *  background and hands it to Android's installer. No browser. */
    fun check() {
        if (vm.updating) return
        vm.updating = true
        notify(activity.getString(R.string.update_busy))
        Thread {
            var failMessage: String? = null
            var confirmUrl: String? = null
            var releaseName = ""
            var releaseBody = ""
            try {
                val conn = (URL("$GITHUB_API/releases/latest").openConnection() as HttpURLConnection).apply {
                    setRequestProperty("Accept", "application/vnd.github+json")
                    setRequestProperty("User-Agent", "EmoFace")
                    connectTimeout = 15_000
                    readTimeout = 15_000
                }
                when (conn.responseCode) {
                    404 -> failMessage = activity.getString(R.string.update_no_release)
                    200 -> {
                        val json = JSONObject(conn.inputStream.bufferedReader().use { it.readText() })
                        val latest = AppUpdate.latestVersionCode(json.optString("tag_name"))
                        if (latest == null || latest <= currentVersionCode()) {
                            failMessage = activity.getString(R.string.update_current)
                        } else {
                            val assets = json.getJSONArray("assets")
                            val pairs = (0 until assets.length()).map {
                                val asset = assets.getJSONObject(it)
                                asset.optString("name") to asset.optString("browser_download_url")
                            }
                            val url = AppUpdate.findApkUrl(pairs)
                            if (url.isNullOrEmpty()) {
                                failMessage = activity.getString(R.string.update_no_apk)
                            } else {
                                confirmUrl = url
                                releaseName = json.optString("name").ifBlank { json.optString("tag_name") }
                                releaseBody = json.optString("body").trim()
                            }
                        }
                    }
                    else -> failMessage = activity.getString(R.string.update_failed, "HTTP ${conn.responseCode}")
                }
                conn.disconnect()
            } catch (e: Exception) {
                failMessage = activity.getString(R.string.update_failed, e.message ?: e.javaClass.simpleName)
            }
            val url = confirmUrl
            val message = failMessage ?: activity.getString(R.string.update_current)
            activity.runOnUiThread {
                if (activity.isDestroyed) {
                    vm.updating = false
                    return@runOnUiThread
                }
                if (url != null) showUpdateConfirm(releaseName, releaseBody, url)
                else {
                    vm.updating = false
                    notify(message)
                }
            }
        }.start()
    }

    private fun showUpdateConfirm(name: String, body: String, url: String) {
        val message = buildString {
            append(activity.getString(R.string.update_msg, name))
            if (body.isNotEmpty()) append("\n\n").append(body)
        }
        MaterialAlertDialogBuilder(activity)
            .setTitle(R.string.update_title)
            .setMessage(message)
            .setNegativeButton(R.string.cancel) { _, _ -> vm.updating = false }
            .setPositiveButton(R.string.update_now) { _, _ -> downloadAndInstall(url) }
            .show()
    }

    private fun downloadAndInstall(url: String) {
        showProgressDialog()
        Thread {
            var apk: File? = null
            var errorMessage: String? = null
            try {
                apk = downloadApk(url) { percent ->
                    activity.runOnUiThread { updateProgress(percent) }
                }
            } catch (e: Exception) {
                errorMessage = activity.getString(R.string.update_failed, e.message ?: e.javaClass.simpleName)
            }
            val downloaded = apk
            val error = errorMessage
            activity.runOnUiThread {
                dismissProgressDialog()
                vm.updating = false
                if (activity.isDestroyed) return@runOnUiThread
                if (downloaded != null) installApk(downloaded)
                else notify(error ?: activity.getString(R.string.update_failed, "unknown"))
            }
        }.start()
    }

    private fun showProgressDialog() {
        val bar = android.widget.ProgressBar(activity, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
        }
        val label = TextView(activity).apply { setText(R.string.update_downloading) }
        val box = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            val pad = (20 * activity.resources.displayMetrics.density).toInt()
            setPadding(pad, 0, pad, 0)
            addView(bar)
            addView(label)
        }
        progressBar = bar
        progressLabel = label
        progressDialog = MaterialAlertDialogBuilder(activity)
            .setTitle(R.string.update_downloading)
            .setView(box)
            .setCancelable(false)
            .show()
    }

    private fun updateProgress(percent: Int) {
        progressBar?.progress = percent
        progressLabel?.text = activity.getString(R.string.update_progress, percent)
    }

    private fun dismissProgressDialog() {
        progressDialog?.dismiss()
        progressDialog = null
        progressBar = null
        progressLabel = null
    }

    private fun downloadApk(url: String, onProgress: (Int) -> Unit = {}): File {
        val conn = (URL(url).openConnection() as HttpURLConnection).apply {
            setRequestProperty("User-Agent", "EmoFace")
            connectTimeout = 15_000
            readTimeout = 60_000
        }
        if (conn.responseCode != 200) {
            conn.disconnect()
            throw IOException("HTTP ${conn.responseCode}")
        }
        val total = conn.contentLength
        val dir = File(activity.cacheDir, "updates").apply { mkdirs() }
        val file = File(dir, "EmoFace-update.apk")
        try {
            conn.inputStream.use { input ->
                file.outputStream().use { out ->
                    val buf = ByteArray(8192)
                    var readTotal = 0L
                    var lastPct = -1
                    while (true) {
                        val n = input.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        readTotal += n
                        if (total > 0) {
                            val pct = (readTotal * 100 / total).toInt()
                            if (pct != lastPct) {
                                lastPct = pct
                                onProgress(pct)
                            }
                        }
                    }
                    if (total > 0 && readTotal != total.toLong()) {
                        throw IOException("incomplete download")
                    }
                }
            }
        } catch (e: Exception) {
            file.delete()  // never hand a partial APK to the installer
            throw e
        } finally {
            conn.disconnect()
        }
        return file
    }

    private fun installApk(file: File) {
        if (Build.VERSION.SDK_INT >= 26 && !activity.packageManager.canRequestPackageInstalls()) {
            notify(activity.getString(R.string.update_permission))
            activity.startActivity(
                Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, Uri.parse("package:${activity.packageName}")))
            return
        }
        val uri = FileProvider.getUriForFile(activity, "${activity.packageName}.fileprovider", file)
        val intent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(uri, "application/vnd.android.package-archive")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        try {
            activity.startActivity(intent)
            notify(activity.getString(R.string.update_install))
        } catch (e: Exception) {
            notify(activity.getString(R.string.update_failed, e.message ?: e.javaClass.simpleName))
        }
    }

    private fun currentVersionCode(): Int {
        val info = activity.packageManager.getPackageInfo(activity.packageName, 0)
        return if (Build.VERSION.SDK_INT >= 28) info.longVersionCode.toInt() else info.versionCode
    }
}
