package com.emoface.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.view.ViewGroup
import android.widget.GridLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import org.json.JSONArray
import java.io.IOException
import java.util.concurrent.Executors

/** Shows the photos of [name]; they come from the Pi over Wi-Fi. */
class PhotoGallery(
    private val activity: AppCompatActivity,
    private val pi: PiWeb,
    private val name: String,
    private val notify: (String) -> Unit,
    private val onAdd: () -> Unit,
    private val onDeleted: () -> Unit,
) {
    private val worker = Executors.newSingleThreadExecutor()
    private val grid = GridLayout(activity).apply { columnCount = 3 }
    private val dialog: AlertDialog
    val isShowing get() = dialog.isShowing

    init {
        val pad = (16 * activity.resources.displayMetrics.density).toInt()
        dialog = MaterialAlertDialogBuilder(activity)
            .setTitle(name)
            .setView(ScrollView(activity).apply {
                setPadding(pad, pad, pad, pad)
                addView(grid)
            })
            .setNegativeButton(R.string.close, null)
            .setPositiveButton(R.string.add_photo, null)
            .create()
        dialog.setOnDismissListener { worker.shutdownNow() }
        dialog.show()
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener { onAdd() }
        load()
    }

    fun close() = dialog.dismiss()

    private fun path(file: String? = null) =
        "/faces/${Uri.encode(name)}" + if (file == null) "" else "/${Uri.encode(file)}"

    /** Runs [work] in the background; errors are shown unless the gallery was closed. */
    private fun background(work: () -> Unit) {
        if (worker.isShutdown) return
        worker.execute {
            try {
                work()
            } catch (e: InterruptedException) {
                // closed
            } catch (e: IOException) {
                if (!worker.isShutdown) activity.runOnUiThread {
                    notify(activity.getString(R.string.failed, e.message ?: ""))
                }
            }
        }
    }

    /** [retries]: how often to ask again, a second apart, while the Pi's detector restarts. */
    fun load(retries: Int = 0) = background {
        var left = retries
        var listed: ByteArray? = null
        while (listed == null) {
            try {
                listed = pi.get(path())
            } catch (e: IOException) {
                if (left-- <= 0) throw e
                Thread.sleep(1000)
            }
        }
        val files = JSONArray(String(listed, Charsets.UTF_8)).let { a -> (0 until a.length()).map(a::getString) }
        activity.runOnUiThread {
            grid.removeAllViews()
            if (files.isEmpty()) grid.addView(TextView(activity).apply { setText(R.string.photos_empty) })
        }
        val cell = (activity.resources.displayMetrics.widthPixels / 4).coerceAtLeast(80)
        for (file in files) {
            val bmp = decodeSampled(pi.get(path(file)), 360) ?: continue
            activity.runOnUiThread {
                grid.addView(ImageView(activity).apply {
                    layoutParams = GridLayout.LayoutParams().apply {
                        width = cell; height = cell
                        setMargins(3, 3, 3, 3)
                    }
                    scaleType = ImageView.ScaleType.CENTER_CROP
                    setImageBitmap(bmp)
                    contentDescription = file
                    setOnClickListener { showPhoto(file) }
                })
            }
        }
    }

    private fun showPhoto(file: String) {
        val img = ImageView(activity).apply { scaleType = ImageView.ScaleType.FIT_CENTER }
        val photo = MaterialAlertDialogBuilder(activity)
            .setTitle(file)
            .setView(img)
            .setNegativeButton(R.string.close, null)
            .setPositiveButton(R.string.delete_photo, null)
            .show()
        photo.getButton(AlertDialog.BUTTON_POSITIVE).apply {
            setTextColor(ContextCompat.getColor(activity, R.color.danger))
            setOnClickListener {
                background {
                    pi.delete(path(file))
                    activity.runOnUiThread {
                        photo.dismiss()
                        load()
                        onDeleted()
                    }
                }
            }
        }
        background {
            val bmp = decodeSampled(pi.get(path(file)), 1200)
            if (bmp != null) activity.runOnUiThread { img.setImageBitmap(bmp) }
        }
        photo.window?.setLayout(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
    }

    private fun decodeSampled(data: ByteArray, maxDim: Int): Bitmap? {
        val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(data, 0, data.size, opts)
        if (opts.outWidth <= 0) return null
        var sample = 1
        while (maxOf(opts.outWidth, opts.outHeight) / sample > maxDim) sample *= 2
        opts.inJustDecodeBounds = false
        opts.inSampleSize = sample
        return BitmapFactory.decodeByteArray(data, 0, data.size, opts)
    }
}
