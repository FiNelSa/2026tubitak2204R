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
import java.util.concurrent.Executors

/** Asks the Pi for one camera picture after another and hands them to [onFrame]
 *  on the main thread until [stop]. A failed request is simply tried again. */
class FramePoller(private val pi: PiWeb, private val onFrame: (Frame) -> Unit) {

    /** [photos] is like "3/8" while the Pi photographs a person, else null. */
    class Frame(val image: Bitmap, val photos: String?, val noFace: Boolean)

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
                val conn = pi.open("/frame.jpg")
                conn.readTimeout = 3000
                val bmp = conn.inputStream.use { BitmapFactory.decodeStream(it) }
                val photos = conn.getHeaderField("X-Photos")
                val noFace = conn.getHeaderField("X-No-Face") == "1"
                conn.disconnect()
                if (bmp != null) main.post { if (!stopped) onFrame(Frame(bmp, photos, noFace)) }
            } catch (e: Exception) {
                if (!logged && !stopped) {
                    logged = true
                    Log.e("SosyalGozlukCam", "frame alinamadi: ${pi.ip}", e)
                }
            }
            try { Thread.sleep(200) } catch (e: InterruptedException) { break }
        }
    }
}

/** Shows what the Pi camera sees while it takes photos of [name]. Hiding it
 *  does not stop the photos. Without [pi] (no Wi-Fi) there is only text. */
class CapturePreview(context: Context, name: String, pi: PiWeb?) {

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
            textSize = 16f
            setPadding(0, 0, 0, pad / 2)
            minLines = 2  // the picture must not jump when the text changes
            setText(if (pi == null) R.string.capture_no_wifi else R.string.cam_connecting)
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
        poller = if (pi == null) null else FramePoller(pi) {
            image.setImageBitmap(it.image)
            status.text = when {
                it.photos == null -> context.getString(R.string.capture_wait)
                it.noFace -> context.getString(R.string.capture_no_face, it.photos)
                else -> context.getString(R.string.capture_progress, it.photos)
            }
        }
        dialog.setOnDismissListener { poller?.stop() }
        dialog.show()
    }

    fun close() = dialog.dismiss()
}
