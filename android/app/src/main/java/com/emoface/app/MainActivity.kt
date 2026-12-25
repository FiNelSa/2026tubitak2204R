package com.emoface.app

import android.Manifest
import android.bluetooth.BluetoothAdapter
import android.bluetooth.BluetoothDevice
import android.bluetooth.BluetoothManager
import android.bluetooth.BluetoothSocket
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.text.InputType
import android.view.View
import android.view.ViewGroup
import android.widget.ArrayAdapter
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.GridLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts.RequestPermission
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.app.AppCompatDelegate
import androidx.lifecycle.ViewModelProvider
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.os.LocaleListCompat
import com.emoface.app.databinding.ActivityMainBinding
import com.google.android.material.bottomsheet.BottomSheetDialog
import com.google.android.material.button.MaterialButton
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.snackbar.Snackbar
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

private const val GITHUB_API = "https://api.github.com/repos/FiNelSa/2026tubitak2204R"
private val NAME_RULE = Regex("[\\p{L}\\p{N}_-]+")

class MainActivity : AppCompatActivity() {

    private lateinit var ui: ActivityMainBinding

    // Connection/session state lives in the ViewModel so it survives activity
    // recreation (rotation, language/dark-mode change); these delegates keep
    // the existing call sites unchanged.
    private val vm: MainViewModel by lazy { ViewModelProvider(this)[MainViewModel::class.java] }

    @Suppress("DEPRECATION")
    private val adapter: BluetoothAdapter? by lazy {
        if (Build.VERSION.SDK_INT >= 31) {
            (getSystemService(BluetoothManager::class.java))?.adapter
        } else {
            BluetoothAdapter.getDefaultAdapter()
        }
    }

    private val io: ExecutorService get() = vm.bt.io
    private val history: StringBuilder get() = vm.history
    private val mainHandler = Handler(Looper.getMainLooper())
    private var watchdog: Runnable? = null
    private var progressDialog: androidx.appcompat.app.AlertDialog? = null
    private var progressBar: android.widget.ProgressBar? = null
    private var progressLabel: TextView? = null

    // Main-thread state. A non-null socket with a null reader means "connecting".
    private var socket: BluetoothSocket?
        get() = vm.bt.socket
        set(value) { vm.bt.socket = value }
    private var reader: BufferedReader?
        get() = vm.bt.reader
        set(value) { vm.bt.reader = value }
    private var deviceName: String
        get() = vm.bt.deviceName
        set(value) { vm.bt.deviceName = value }
    private var busyText: String?
        get() = vm.busyText
        set(value) { vm.busyText = value }
    private var faces: List<Face>
        get() = vm.faces
        set(value) { vm.faces = value }
    private var updating: Boolean
        get() = vm.updating
        set(value) { vm.updating = value }

    // Pi Wi-Fi address (learned from STATUS) + photo gallery dialog state.
    private var piIp: String = ""
    private var onStatus: ((JSONObject) -> Unit)? = null
    private var reconnect: Runnable? = null  // set while the Pi installs an update
    private var preview: CapturePreview? = null
    private var photosDialog: androidx.appcompat.app.AlertDialog? = null
    private var photosGrid: GridLayout? = null
    private var photosName: String? = null
    private var photosExecutor: ExecutorService? = null

    private val askPermission = registerForActivityResult(RequestPermission()) { granted ->
        if (granted) connectLastOrPick() else notify(getString(R.string.no_permission))
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        ui = ActivityMainBinding.inflate(layoutInflater)
        setContentView(ui.root)
        piIp = prefs().getString("pi_ip", "") ?: ""

        ui.btnConnect.setOnClickListener {
            if (socket != null) disconnect()
            else if (Build.VERSION.SDK_INT >= 31 &&
                checkSelfPermission(Manifest.permission.BLUETOOTH_CONNECT) != PackageManager.PERMISSION_GRANTED
            ) askPermission.launch(Manifest.permission.BLUETOOTH_CONNECT)
            else connectLastOrPick()
        }
        ui.btnAdd.setOnClickListener {
            askName(R.string.add_face, R.string.start, getString(R.string.add_help), "") {
                takePhotos("ENROLL", it)
            }
        }
        ui.btnRestart.setOnClickListener { send("RESTART") }
        ui.btnMore.setOnClickListener { showMenu() }
        ui.listFaces.setOnItemClickListener { _, _, i, _ -> showPerson(faces[i]) }
        if (faces.isNotEmpty()) bindFaces()  // retained across recreation
        render()
    }

    override fun onDestroy() {
        closePreview()
        stopReconnecting()
        super.onDestroy()
    }

    // No connection cleanup here: MainViewModel.onCleared() closes the socket and
    // shuts the IO thread down when the activity truly finishes.

    // ---------------------------------------------------------------- UI

    private fun render() {
        trimHistory()
        val connected = reader != null
        val idle = connected && busyText == null
        ui.tvStatus.text = when {
            connected -> getString(R.string.status_connected, deviceName)
            socket != null -> getString(R.string.status_connecting)
            else -> getString(R.string.status_disconnected)
        }
        ui.dot.background.mutate().setTint(
            ContextCompat.getColor(this, if (connected) R.color.ok else R.color.secondary))
        ui.btnConnect.isEnabled = reconnect == null
        ui.btnConnect.setText(if (socket != null) R.string.disconnect else R.string.connect)
        ui.btnAdd.isEnabled = idle
        ui.listFaces.isEnabled = idle
        ui.btnRestart.isEnabled = idle
        ui.busy.visibility = if (busyText != null) View.VISIBLE else View.GONE
        ui.tvBusy.text = busyText
        ui.listFaces.visibility = if (faces.isEmpty()) View.GONE else View.VISIBLE
        ui.tvEmpty.visibility = if (faces.isEmpty()) View.VISIBLE else View.GONE
        ui.tvEmpty.setText(if (connected) R.string.empty else R.string.empty_off)
    }

    private fun showFaces(json: String) {
        val array = JSONObject(json).getJSONArray("faces")
        faces = (0 until array.length()).map {
            val o = array.getJSONObject(it)
            Face(o.getString("name"), o.getInt("photos"), o.getBoolean("has_voice"))
        }
        bindFaces()
    }

    private fun bindFaces() {
        ui.listFaces.adapter = object : ArrayAdapter<Face>(this, R.layout.list_item_face, R.id.name, faces) {
            override fun getView(position: Int, convertView: View?, parent: ViewGroup): View {
                val row = convertView ?: layoutInflater.inflate(R.layout.list_item_face, parent, false)
                val face = faces[position]
                row.findViewById<TextView>(R.id.avatar).text = face.name.take(1).uppercase(currentLocale())
                row.findViewById<TextView>(R.id.name).text = face.name
                row.findViewById<TextView>(R.id.detail).text = resources.getQuantityString(
                    R.plurals.detail, face.photos, face.photos,
                    getString(if (face.hasVoice) R.string.voice_yes else R.string.voice_no))
                return row
            }
        }
    }

    private fun showNetworks(json: JSONObject) {
        val array = json.getJSONArray("networks")
        val names = (0 until array.length()).map { array.getString(it) }
        val current = json.getString("current")
        val title = if (current.isEmpty()) getString(R.string.wifi_none)
            else getString(R.string.wifi_current, current)
        MaterialAlertDialogBuilder(this)
            .setTitle(title)
            .setItems((names + getString(R.string.wifi_other)).toTypedArray()) { _, i ->
                askWifi(names.getOrNull(i))
            }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }

    /** ssid null ise ağ adı da elle girilir (gizli ağ). */
    private fun askWifi(ssid: String?) {
        val name = EditText(this).apply {
            setHint(R.string.wifi_name)
            inputType = InputType.TYPE_CLASS_TEXT
        }
        val password = EditText(this).apply {
            setHint(R.string.wifi_password)
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
        }
        val pad = (20 * resources.displayMetrics.density).toInt()
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, 0, pad, 0)
            if (ssid == null) addView(name)
            addView(password)
        }
        MaterialAlertDialogBuilder(this)
            .setTitle(ssid ?: getString(R.string.wifi_other))
            .setView(box)
            .setNegativeButton(R.string.cancel, null)
            .setPositiveButton(R.string.wifi_join) { _, _ ->
                val json = JSONObject()
                    .put("ssid", ssid ?: name.text.toString())
                    .put("password", password.text.toString())
                send("WIFI_CONNECT $json", getString(R.string.busy_wifi))
            }
            .show()
    }

    private fun sheet(title: String, actions: List<Pair<Int, () -> Unit>>) {
        val dialog = BottomSheetDialog(this)
        val pad = (16 * resources.displayMetrics.density).toInt()
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
        }
        box.addView(TextView(this).apply {
            text = title
            textSize = 20f
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            setPadding(pad, 0, pad, pad / 2)
        })
        for ((label, action) in actions) {
            box.addView(MaterialButton(this, null, com.google.android.material.R.attr.borderlessButtonStyle).apply {
                setText(label)
                textSize = 17f
                isAllCaps = false
                letterSpacing = 0f
                minHeight = pad * 3
                if (label == R.string.delete_face || label == R.string.shutdown) setTextColor(ContextCompat.getColor(context, R.color.danger))
                setOnClickListener { dialog.dismiss(); action() }
            })
        }
        dialog.setContentView(box)
        dialog.show()
    }

    private fun showMenu() {
        val actions = mutableListOf<Pair<Int, () -> Unit>>()
        if (reader != null && busyText == null) {
            actions += R.string.camera to {
                withPiIp { ip ->
                    if (ip.isBlank()) notify(getString(R.string.camera_no_wifi))
                    else startActivity(Intent(this, CamActivity::class.java).putExtra("ip", ip))
                }
            }
            actions += R.string.scan_distance to { send("DISTANCE") }
            actions += R.string.wifi to { send("WIFI_LIST", getString(R.string.busy_scan)) }
            actions += R.string.refresh to { send("LIST") }
            actions += R.string.retrain to { send("RETRAIN") }
            actions += R.string.rollback to { send("ROLLBACK") }
            actions += R.string.update_pi to { askPiUpdate() }
            actions += R.string.shutdown to { confirmShutdown() }
        }
        actions += (if (isEnglish()) R.string.lang_tr else R.string.lang_en) to {
            setLanguage(if (isEnglish()) "tr" else "en")
        }
        if (reader == null) {
            actions += R.string.choose_device to { pickDeviceOrAsk() }
        }
        actions += R.string.update_app to { checkUpdate() }
        actions += R.string.log to {
            val logView = TextView(this).apply {
                text = history.toString()
                setTextIsSelectable(true)
                val pad = (20 * resources.displayMetrics.density).toInt()
                setPadding(pad, 0, pad, 0)
            }
            MaterialAlertDialogBuilder(this).setTitle(R.string.log).setView(logView)
                .setPositiveButton(R.string.close, null).show()
            Unit
        }
        sheet(getString(R.string.more), actions)
    }

    private fun showPerson(face: Face) = sheet(face.name, listOf(
        R.string.rename_face to {
            askName(R.string.rename_face, R.string.save, null, face.name) { send("RENAME ${face.name} $it") }
        },
        R.string.photos to { openPhotos(face.name) },
        R.string.voice to { send("VOICE ${face.name}") },
        R.string.delete_face to {
            val d = MaterialAlertDialogBuilder(this)
                .setTitle(getString(R.string.confirm_delete, face.name))
                .setMessage(R.string.confirm_delete_msg)
                .setNegativeButton(R.string.cancel, null)
                .setPositiveButton(R.string.delete_face) { _, _ -> send("DELETE ${face.name}") }
                .show()
            d.getButton(android.content.DialogInterface.BUTTON_POSITIVE)
                .setTextColor(ContextCompat.getColor(this, R.color.danger))
        }
    ))

    // ---------------------------------------------------------------- Pi update

    private fun askPiUpdate() = withPiIp { ip ->
        if (ip.isBlank()) notify(getString(R.string.update_pi_no_wifi))
        else MaterialAlertDialogBuilder(this)
            .setTitle(R.string.confirm_update_pi)
            .setMessage(R.string.confirm_update_pi_msg)
            .setNegativeButton(R.string.cancel, null)
            .setPositiveButton(R.string.update_now) { _, _ ->
                send("UPDATE", getString(R.string.busy_update_pi))
            }
            .show()
    }

    /** The Pi has downloaded [version] and now restarts its Bluetooth service.
     *  Connects again and checks that this version is really the one running. */
    private fun waitForUpdate(version: String) {
        val device = vm.bt.device ?: return disconnect()
        disconnect()
        var tries = 6
        val attempt = object : Runnable {
            override fun run() {
                connect(device, onFail = {
                    if (--tries > 0) {
                        busyText = getString(R.string.busy_restart_pi)
                        mainHandler.postDelayed(this, 8_000)
                    } else {
                        stopReconnecting()
                        showUpdateResult(R.string.update_pi_unknown)
                    }
                    render()
                }) {
                    stopReconnecting()
                    withStatus { status ->
                        showUpdateResult(
                            if (status.optString("version") == version) R.string.update_pi_done
                            else R.string.update_pi_reverted)
                        send("LIST")
                    }
                }
            }
        }
        reconnect = attempt
        busyText = getString(R.string.busy_restart_pi)
        // Long enough for the Pi to install, check itself and, if needed, go back.
        mainHandler.postDelayed(attempt, 35_000)
        render()
    }

    private fun stopReconnecting() {
        val waiting = reconnect ?: return
        mainHandler.removeCallbacks(waiting)
        reconnect = null
        busyText = null
    }

    private fun showUpdateResult(message: Int) {
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.update_pi)
            .setMessage(message)
            .setPositiveButton(R.string.close, null)
            .show()
    }

    private fun confirmShutdown() {
        val d = MaterialAlertDialogBuilder(this)
            .setTitle(R.string.confirm_shutdown)
            .setMessage(R.string.confirm_shutdown_msg)
            .setNegativeButton(R.string.cancel, null)
            .setPositiveButton(R.string.shutdown) { _, _ -> send("SHUTDOWN") }
            .show()
        d.getButton(android.content.DialogInterface.BUTTON_POSITIVE)
            .setTextColor(ContextCompat.getColor(this, R.color.danger))
    }

    private fun askName(title: Int, ok: Int, help: String?, initial: String, done: (String) -> Unit) {
        val input = EditText(this).apply {
            setHint(R.string.hint_name)
            setText(initial)
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_WORDS
        }
        val pad = (20 * resources.displayMetrics.density).toInt()
        val box = FrameLayout(this).apply { setPadding(pad, 0, pad, 0); addView(input) }
        val dialog = MaterialAlertDialogBuilder(this)
            .setTitle(title).setMessage(help).setView(box)
            .setNegativeButton(R.string.cancel, null)
            .setPositiveButton(ok, null)
            .show()
        dialog.getButton(android.content.DialogInterface.BUTTON_POSITIVE).setOnClickListener {
            val name = input.text.toString().trim()
            if (NAME_RULE.matches(name)) { dialog.dismiss(); done(name) }
            else input.error = getString(R.string.bad_name)
        }
    }

    private fun askDistance(current: Double) {
        val input = EditText(this).apply {
            setHint(R.string.scan_distance)
            setText(current.toString())
            inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_FLAG_DECIMAL
        }
        val pad = (20 * resources.displayMetrics.density).toInt()
        val box = FrameLayout(this).apply { setPadding(pad, 0, pad, 0); addView(input) }
        val dialog = MaterialAlertDialogBuilder(this)
            .setTitle(R.string.scan_distance).setMessage(R.string.scan_distance_help).setView(box)
            .setNegativeButton(R.string.cancel, null)
            .setPositiveButton(R.string.save, null)
            .show()
        dialog.getButton(android.content.DialogInterface.BUTTON_POSITIVE).setOnClickListener {
            val v = input.text.toString().trim().replace(',', '.').toDoubleOrNull()
            if (v != null && v in 0.5..10.0) { dialog.dismiss(); send("SETDISTANCE $v") }
            else input.error = getString(R.string.bad_distance)
        }
    }

    // ------------------------------------------------------------- Photo gallery

    private fun openPhotos(name: String) {
        if (piIp.isNotBlank()) showPhotos(name, piIp)
        else withPiIp { ip ->
            if (ip.isNotBlank()) showPhotos(name, ip) else notify(getString(R.string.camera_no_wifi))
        }
    }

    /** Asks the Pi for its Wi-Fi address (blank = no Wi-Fi), then runs [next]. */
    private fun withPiIp(next: (String) -> Unit) = withStatus { next(it.optString("ip")) }

    private fun withStatus(next: (JSONObject) -> Unit) {
        onStatus = next
        send("STATUS")
    }

    /** ENROLL or ADD_PHOTO, showing what the camera sees until the Pi answers. */
    private fun takePhotos(cmd: String, name: String) = withPiIp { ip ->
        closePreview()
        preview = CapturePreview(this, name, ip)
        send("$cmd $name", getString(R.string.busy_add))
    }

    private fun closePreview() {
        preview?.close()
        preview = null
    }

    private fun showPhotos(name: String, ip: String) {
        photosName = name
        photosExecutor?.shutdownNow()
        photosExecutor = Executors.newSingleThreadExecutor()
        val pad = (16 * resources.displayMetrics.density).toInt()
        val grid = GridLayout(this).apply { columnCount = 3 }
        photosGrid = grid
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad)
            addView(ScrollView(this@MainActivity).apply {
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f)
                addView(grid)
            })
        }
        val dialog = MaterialAlertDialogBuilder(this)
            .setTitle(name)
            .setView(box)
            .setNegativeButton(R.string.close, null)
            .setPositiveButton(R.string.add_photo, null)
            .create()
        dialog.setOnDismissListener {
            photosExecutor?.shutdownNow()
            photosExecutor = null
            photosDialog = null
            photosGrid = null
            photosName = null
        }
        photosDialog = dialog
        dialog.show()
        dialog.getButton(android.content.DialogInterface.BUTTON_POSITIVE)
            .setOnClickListener { takePhotos("ADD_PHOTO", name) }
        loadPhotos(name, ip)
    }

    /** [retries]: how often to ask again, a second apart, while the Pi's detector restarts. */
    private fun loadPhotos(name: String, ip: String, retries: Int = 0) {
        val exec = photosExecutor ?: return
        val grid = photosGrid ?: return
        exec.execute {
            try {
                var left = retries
                var listed: ByteArray? = null
                while (listed == null) {
                    try {
                        listed = httpBytes("http://$ip:8080/faces/${Uri.encode(name)}")
                    } catch (e: IOException) {
                        if (left-- <= 0) throw e
                        Thread.sleep(1000)
                    }
                }
                val files = JSONArray(String(listed, Charsets.UTF_8)).let {
                    (0 until it.length()).map { i -> it.getString(i) }
                }
                runOnUiThread {
                    grid.removeAllViews()
                    if (files.isEmpty()) {
                        grid.addView(TextView(this).apply { setText(R.string.photos_empty) })
                    }
                }
                val cell = (resources.displayMetrics.widthPixels / 3).coerceAtLeast(80)
                for (file in files) {
                    if (isDestroyed) return@execute
                    val bmp = decodeSampled(
                        httpBytes("http://$ip:8080/faces/${Uri.encode(name)}/${Uri.encode(file)}"), 360)
                        ?: continue
                    val view = ImageView(this).apply {
                        layoutParams = GridLayout.LayoutParams().apply {
                            width = cell; height = cell
                            setMargins(3, 3, 3, 3)
                        }
                        scaleType = ImageView.ScaleType.CENTER_CROP
                        setImageBitmap(bmp)
                        contentDescription = file
                        setOnClickListener { showPhotoPreview(name, file, ip) }
                    }
                    runOnUiThread { grid.addView(view) }
                }
            } catch (e: InterruptedException) {
                // The gallery was closed.
            } catch (e: Exception) {
                runOnUiThread { notify(getString(R.string.failed, e.message ?: "")) }
            }
        }
    }

    private fun showPhotoPreview(name: String, file: String, ip: String) {
        val img = ImageView(this).apply { scaleType = ImageView.ScaleType.FIT_CENTER }
        val dialog = MaterialAlertDialogBuilder(this)
            .setTitle(file)
            .setView(img)
            .setNegativeButton(R.string.close, null)
            .setPositiveButton(R.string.delete_photo, null)
            .create()
        dialog.show()
        dialog.getButton(android.content.DialogInterface.BUTTON_POSITIVE)
            .setTextColor(ContextCompat.getColor(this, R.color.danger))
        dialog.getButton(android.content.DialogInterface.BUTTON_POSITIVE)
            .setOnClickListener {
                (photosExecutor ?: Executors.newSingleThreadExecutor()).execute {
                    try {
                        val url = URL("http://$ip:8080/faces/${Uri.encode(name)}/${Uri.encode(file)}")
                        val conn = url.openConnection() as HttpURLConnection
                        conn.requestMethod = "DELETE"
                        conn.connectTimeout = 5000
                        conn.readTimeout = 5000
                        val ok = conn.responseCode in 200..299
                        conn.disconnect()
                        runOnUiThread {
                            if (ok) {
                                dialog.dismiss()
                                loadPhotos(name, ip)
                                send("LIST")
                            } else notify(getString(R.string.failed, "HTTP"))
                        }
                    } catch (e: Exception) {
                        runOnUiThread { notify(getString(R.string.failed, e.message ?: "")) }
                    }
                }
            }
        (photosExecutor ?: Executors.newSingleThreadExecutor()).execute {
            try {
                val bmp = decodeSampled(
                    httpBytes("http://$ip:8080/faces/${Uri.encode(name)}/${Uri.encode(file)}"), 1200)
                if (bmp != null) runOnUiThread { img.setImageBitmap(bmp) }
            } catch (e: Exception) {
                runOnUiThread { notify(getString(R.string.failed, e.message ?: "")) }
            }
        }
        dialog.window?.setLayout(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
    }

    private fun httpBytes(url: String, method: String = "GET"): ByteArray {
        val conn = URL(url).openConnection() as HttpURLConnection
        conn.requestMethod = method
        conn.connectTimeout = 5000
        conn.readTimeout = 10000
        conn.useCaches = false
        val code = conn.responseCode
        if (code !in 200..299) {
            conn.disconnect()
            throw IOException("HTTP $code")
        }
        return conn.inputStream.use { it.readBytes() }
    }

    private fun decodeSampled(data: ByteArray, maxDim: Int): android.graphics.Bitmap? {
        val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(data, 0, data.size, opts)
        if (opts.outWidth <= 0) return null
        var sample = 1
        while (maxOf(opts.outWidth, opts.outHeight) / sample > maxDim) sample *= 2
        opts.inJustDecodeBounds = false
        opts.inSampleSize = sample
        return BitmapFactory.decodeByteArray(data, 0, data.size, opts)
    }

    private fun notify(message: String) {
        history.appendLine(message)
        trimHistory()
        Snackbar.make(ui.root, message, Snackbar.LENGTH_LONG).setAnchorView(ui.btnAdd).show()
    }

    /** Keep the in-memory log bounded (last ~8 KB) for long sessions. */
    private fun trimHistory() {
        while (history.length > 8192) {
            val idx = history.indexOf("\n")
            if (idx < 0) break
            history.delete(0, idx + 1)
        }
    }

    private fun prefs() = getSharedPreferences("prefs", MODE_PRIVATE)

    private fun pickDeviceOrAsk() {
        if (Build.VERSION.SDK_INT >= 31 &&
            checkSelfPermission(Manifest.permission.BLUETOOTH_CONNECT) != PackageManager.PERMISSION_GRANTED
        ) askPermission.launch(Manifest.permission.BLUETOOTH_CONNECT)
        else pickDevice()
    }

    /** Reconnect the last used device directly; fall back to the picker. */
    private fun connectLastOrPick() {
        val bt = adapter ?: return notify(getString(R.string.no_bt))
        if (!bt.isEnabled) return notify(getString(R.string.bt_off))
        val last = prefs().getString("last_bt_address", null)
        val match = try {
            bt.bondedDevices.firstOrNull { it.address == last }
        } catch (e: SecurityException) {
            null
        }
        if (match != null) connect(match) else pickDevice()
    }

    // ------------------------------------------------------------- Busy watchdog

    /** If the Pi never replies, offer disconnect instead of spinning forever. */
    private fun scheduleWatchdog(cmd: String) {
        cancelWatchdog()
        val timeoutMs = when {
            cmd == "UPDATE" -> 330_000L
            cmd.startsWith("ENROLL") -> 150_000L
            cmd.startsWith("ADD_PHOTO") -> 120_000L
            cmd.startsWith("VOICE") -> 90_000L
            cmd.startsWith("WIFI_CONNECT") -> 60_000L
            else -> 45_000L
        }
        val r = Runnable {
            if (busyText != null && !isDestroyed) {
                MaterialAlertDialogBuilder(this)
                    .setTitle(R.string.busy_timeout_title)
                    .setMessage(R.string.busy_timeout_msg)
                    .setNegativeButton(R.string.later, null)
                    .setPositiveButton(R.string.disconnect) { _, _ -> disconnect() }
                    .show()
            }
        }
        watchdog = r
        mainHandler.postDelayed(r, timeoutMs)
    }

    private fun cancelWatchdog() {
        watchdog?.let { mainHandler.removeCallbacks(it) }
        watchdog = null
    }

    // ---------------------------------------------------------------- Language

    @Suppress("DEPRECATION")
    private fun currentLocale(): Locale =
        if (Build.VERSION.SDK_INT >= 24) resources.configuration.locales.get(0) ?: Locale.ROOT
        else resources.configuration.locale ?: Locale.ROOT

    private fun isEnglish(): Boolean = currentLocale().language == "en"

    private fun setLanguage(tag: String) {
        AppCompatDelegate.setApplicationLocales(LocaleListCompat.forLanguageTags(tag))
    }

    // ---------------------------------------------------------------- App update

    /** Checks the latest GitHub release (tag = "v" + versionCode); if newer,
     *  asks first (showing the release notes), then downloads its APK in the
     *  background and hands it to Android's installer. No browser. */
    private fun checkUpdate() {
        if (updating) return
        updating = true
        notify(getString(R.string.update_busy))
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
                    404 -> failMessage = getString(R.string.update_no_release)
                    200 -> {
                        val json = JSONObject(conn.inputStream.bufferedReader().use { it.readText() })
                        val latest = AppUpdate.latestVersionCode(json.optString("tag_name"))
                        if (latest == null || latest <= currentVersionCode()) {
                            failMessage = getString(R.string.update_current)
                        } else {
                            val assets = json.getJSONArray("assets")
                            val pairs = (0 until assets.length()).map {
                                val asset = assets.getJSONObject(it)
                                asset.optString("name") to asset.optString("browser_download_url")
                            }
                            val url = AppUpdate.findApkUrl(pairs)
                            if (url.isNullOrEmpty()) {
                                failMessage = getString(R.string.update_no_apk)
                            } else {
                                confirmUrl = url
                                releaseName = json.optString("name").ifBlank { json.optString("tag_name") }
                                releaseBody = json.optString("body").trim()
                            }
                        }
                    }
                    else -> failMessage = getString(R.string.update_failed, "HTTP ${conn.responseCode}")
                }
                conn.disconnect()
            } catch (e: Exception) {
                failMessage = getString(R.string.update_failed, e.message ?: e.javaClass.simpleName)
            }
            val url = confirmUrl
            val message = failMessage ?: getString(R.string.update_current)
            runOnUiThread {
                if (isDestroyed) {
                    updating = false
                    return@runOnUiThread
                }
                if (url != null) showUpdateConfirm(releaseName, releaseBody, url)
                else {
                    updating = false
                    notify(message)
                }
            }
        }.start()
    }

    private fun showUpdateConfirm(name: String, body: String, url: String) {
        val message = buildString {
            append(getString(R.string.update_msg, name))
            if (body.isNotEmpty()) append("\n\n").append(body)
        }
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.update_title)
            .setMessage(message)
            .setNegativeButton(R.string.cancel) { _, _ -> updating = false }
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
                    runOnUiThread { updateProgress(percent) }
                }
            } catch (e: Exception) {
                errorMessage = getString(R.string.update_failed, e.message ?: e.javaClass.simpleName)
            }
            val downloaded = apk
            val error = errorMessage
            runOnUiThread {
                dismissProgressDialog()
                updating = false
                if (isDestroyed) return@runOnUiThread
                if (downloaded != null) installApk(downloaded)
                else notify(error ?: getString(R.string.update_failed, "unknown"))
            }
        }.start()
    }

    private fun showProgressDialog() {
        val bar = android.widget.ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
        }
        val label = TextView(this).apply { setText(R.string.update_downloading) }
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val pad = (20 * resources.displayMetrics.density).toInt()
            setPadding(pad, 0, pad, 0)
            addView(bar)
            addView(label)
        }
        progressBar = bar
        progressLabel = label
        progressDialog = MaterialAlertDialogBuilder(this)
            .setTitle(R.string.update_downloading)
            .setView(box)
            .setCancelable(false)
            .show()
    }

    private fun updateProgress(percent: Int) {
        progressBar?.progress = percent
        progressLabel?.text = getString(R.string.update_progress, percent)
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
        val dir = File(cacheDir, "updates").apply { mkdirs() }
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
        if (Build.VERSION.SDK_INT >= 26 && !packageManager.canRequestPackageInstalls()) {
            notify(getString(R.string.update_permission))
            startActivity(
                Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, Uri.parse("package:$packageName")))
            return
        }
        val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", file)
        val intent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(uri, "application/vnd.android.package-archive")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        try {
            startActivity(intent)
            notify(getString(R.string.update_install))
        } catch (e: Exception) {
            notify(getString(R.string.update_failed, e.message ?: e.javaClass.simpleName))
        }
    }

    private fun currentVersionCode(): Int {
        val info = packageManager.getPackageInfo(packageName, 0)
        return if (Build.VERSION.SDK_INT >= 28) info.longVersionCode.toInt() else info.versionCode
    }

    // ---------------------------------------------------------------- Bluetooth

    private fun pickDevice() {
        val bt = adapter ?: return notify(getString(R.string.no_bt))
        if (!bt.isEnabled) return notify(getString(R.string.bt_off))
        if (Build.VERSION.SDK_INT >= 31 &&
            checkSelfPermission(Manifest.permission.BLUETOOTH_CONNECT) != PackageManager.PERMISSION_GRANTED
        ) {
            askPermission.launch(Manifest.permission.BLUETOOTH_CONNECT)
            return
        }
        val paired = bt.bondedDevices.toList()
        if (paired.isEmpty()) return notify(getString(R.string.no_paired_devices))
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.choose_device)
            .setItems(paired.map { it.name ?: it.address }.toTypedArray()) { _, i -> connect(paired[i]) }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }

    /** [onFail] replaces the usual message and forgetting the device. */
    private fun connect(
        device: BluetoothDevice,
        onFail: (() -> Unit)? = null,
        onReady: () -> Unit = { send("LIST") },
    ) {
        if (Build.VERSION.SDK_INT >= 31 &&
            checkSelfPermission(Manifest.permission.BLUETOOTH_CONNECT) != PackageManager.PERMISSION_GRANTED
        ) {
            askPermission.launch(Manifest.permission.BLUETOOTH_CONNECT)
            return
        }
        val s = try {
            vm.bt.newSocket(device)
        } catch (e: IOException) {
            return notify(getString(R.string.connect_failed))
        }
        deviceName = device.name ?: device.address
        prefs().edit().putString("last_bt_address", device.address).apply()
        render()
        io.execute {
            try {
                s.connect()
                val input = s.inputStream.bufferedReader()
                runOnUiThread {
                    if (socket === s) { reader = input; onReady() }
                }
            } catch (e: IOException) {
                runOnUiThread {
                    if (onFail != null) {
                        if (socket === s && !isDestroyed) { disconnect(); onFail() }
                        return@runOnUiThread
                    }
                    // Forget a device that no longer answers, so the next
                    // Connect tap falls back to the picker.
                    if (prefs().getString("last_bt_address", null) == device.address) {
                        prefs().edit().remove("last_bt_address").apply()
                    }
                    drop(s, getString(R.string.connect_failed))
                }
            }
        }
    }

    private fun send(cmd: String, busy: String = getString(R.string.busy)) {
        val s = socket ?: return
        val input = reader ?: return
        busyText = busy
        history.appendLine("> ${cmd.substringBefore(' ')}")
        scheduleWatchdog(cmd)
        render()
        io.execute {
            val reply = try {
                s.outputStream.write("$cmd\n".toByteArray())
                input.readLine()
            } catch (e: IOException) {
                null
            }
            runOnUiThread { handle(s, cmd, reply) }
        }
    }

    private fun handle(s: BluetoothSocket, cmd: String, reply: String?) {
        if (socket !== s || isDestroyed) return
        cancelWatchdog()
        val next = onStatus.also { onStatus = null }
        if (cmd != "STATUS") closePreview()
        if (reply == null) return drop(s, getString(R.string.lost))
        history.appendLine(reply)
        busyText = null
        if (!reply.startsWith("OK")) {
            notify(getString(R.string.failed, reply.removePrefix("ERR ")))
        } else if (cmd == "LIST") {
            try { showFaces(reply.removePrefix("OK ")) }
            catch (e: org.json.JSONException) { notify(getString(R.string.failed, reply)) }
        } else if (cmd == "WIFI_LIST") {
            try { showNetworks(JSONObject(reply.removePrefix("OK "))) }
            catch (e: org.json.JSONException) { notify(getString(R.string.failed, reply)) }
        } else if (cmd == "STATUS") {
            try {
                val status = JSONObject(reply.removePrefix("OK "))
                val ip = status.optString("ip")
                if (ip.isNotBlank()) {
                    piIp = ip
                    prefs().edit().putString("pi_ip", ip).apply()
                }
                next?.invoke(status)
            } catch (e: org.json.JSONException) { notify(getString(R.string.failed, reply)) }
        } else if (cmd == "DISTANCE") {
            val v = reply.removePrefix("OK ").trim().toDoubleOrNull()
            if (v != null) askDistance(v)
            else notify(getString(R.string.failed, reply))
        } else if (cmd == "UPDATE") {
            val version = reply.removePrefix("OK ")
            if (version != "current") return waitForUpdate(version)
            notify(getString(R.string.update_pi_current))
        } else if (cmd == "SHUTDOWN") {
            disconnect()
            MaterialAlertDialogBuilder(this)
                .setTitle(R.string.shutting_down)
                .setMessage(R.string.shutting_down_msg)
                .setPositiveButton(R.string.close, null)
                .show()
        } else if (cmd.startsWith("ADD_PHOTO ")) {
            notify(reply.removePrefix("OK "))
            if (photosDialog?.isShowing == true && photosName != null && piIp.isNotBlank()) {
                loadPhotos(photosName!!, piIp, retries = 15)
            }
            return send("LIST")
        } else {
            notify(getString(R.string.done))
            return send("LIST")
        }
        render()
    }

    /** Closing from the main thread also unblocks a pending connect or read. */
    private fun close() {
        vm.bt.close()
        busyText = null
        faces = emptyList()
        onStatus = null
        closePreview()
        cancelWatchdog()
    }

    private fun disconnect() {
        close()
        render()
    }

    private fun drop(s: BluetoothSocket, message: String) {
        if (socket !== s || isDestroyed) return
        disconnect()
        notify(message)
    }
}
