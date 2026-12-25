package com.emoface.app

import android.os.Bundle
import android.view.View
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.emoface.app.databinding.ActivityCamBinding

/** Full-screen live Pi camera (landscape, immersive). Polls annotated JPEGs
 *  over Wi-Fi; boxes/labels are burned in by the Pi. */
class CamActivity : AppCompatActivity() {

    private lateinit var ui: ActivityCamBinding
    private var poller: FramePoller? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        ui = ActivityCamBinding.inflate(layoutInflater)
        setContentView(ui.root)
        ui.btnCamClose.setOnClickListener { finish() }

        val ip = intent.getStringExtra("ip").orEmpty()
        if (ip.isBlank()) {
            finish()
            return
        }
        poller = FramePoller(PiWeb(ip, intent.getStringExtra("key").orEmpty())) {
            ui.camImage.setImageBitmap(it.image)
            ui.camConnecting.visibility = View.GONE
            ui.camLivePill.visibility = View.VISIBLE
        }
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) hideBars()
    }

    private fun hideBars() {
        WindowInsetsControllerCompat(window, window.decorView).apply {
            hide(WindowInsetsCompat.Type.systemBars())
            systemBarsBehavior =
                WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        }
    }

    override fun onDestroy() {
        poller?.stop()
        super.onDestroy()
    }
}
