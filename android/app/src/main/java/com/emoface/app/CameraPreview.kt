package com.emoface.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.WindowManager
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AlertDialog
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors

/** Asks the Pi for one camera picture after another and hands them to [onFrame]
 *  on the main thread until [stop]. A failed request is simply tried again. */
class FramePoller(ip: String, private val onFrame: (Bitmap) -> Unit) {

    private val url = URL("http://$ip:8080/frame.jpg")
    private val main = Handler(Looper.getMainLooper())
    private val thread = Executors.newSingleThreadExecutor()
    @Volatile private var stopped = false

    init { thread.execute { loop() } }

    fun stop() {
        stopped = true
        thread.shutdownNow()
    }

    private fun loop() {
        var logged = false
        while (!stopped) {
            try {
                val conn = url.openConnection() as HttpURLConnection
                conn.connectTimeout = 3000
                conn.readTimeout = 3000
                conn.useCaches = false
                val bmp = conn.inputStream.use { BitmapFactory.decodeStream(it) }
                conn.disconnect()
                if (bmp != null) main.post { if (!stopped) onFrame(bmp) }
            } catch (e: Exception) {
                if (!logged && !stopped) {
                    logged = true
                    Log.e("SosyalGozlukCam", "frame alinamadi: $url", e)
                }
            }
            try { Thread.sleep(200) } catch (e: InterruptedException) { break }
        }
    }
}

/** Shows what the Pi camera sees while it takes photos of [name]. Hiding it
 *  does not stop the photos. A blank [ip] means the Pi has no Wi-Fi. */
class CapturePreview(context: Context, name: String, ip: String) {

    private val dialog: AlertDialog
    private val poller: FramePoller?

    init {
        val screen = context.resources.displayMetrics
        val pad = (20 * screen.density).toInt()
        val image = ImageView(context).apply {
            adjustViewBounds = true
            // Leaves room for the text and button even after turning the phone sideways.
            maxHeight = minOf(screen.widthPixels, screen.heightPixels) * 2 / 5
            contentDescription = context.getString(R.string.camera)
        }
        val status = TextView(context).apply {
            setText(if (ip.isBlank()) R.string.capture_no_wifi else R.string.cam_connecting)
        }
        val box = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad / 2, pad, 0)
            addView(status)
            addView(image, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT))
        }
        dialog = MaterialAlertDialogBuilder(context)
            .setTitle(name)
            .setMessage(R.string.busy_add)
            .setView(box)
            // The default margins are so tall that the button does not fit in landscape.
            .setBackgroundInsetTop(pad / 2)
            .setBackgroundInsetBottom(pad / 2)
            .setNegativeButton(R.string.hide, null)
            .create()
        dialog.setCanceledOnTouchOutside(false)
        dialog.window?.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        poller = if (ip.isBlank()) null else FramePoller(ip) {
            status.visibility = android.view.View.GONE
            image.setImageBitmap(it)
        }
        dialog.setOnDismissListener { poller?.stop() }
        dialog.show()
    }

    fun close() = dialog.dismiss()
}
