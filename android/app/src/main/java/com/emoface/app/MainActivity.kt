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
import com.emoface.app.GlassSheet.Item
import com.emoface.app.databinding.ActivityMainBinding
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
    private val updater by lazy { AppUpdater(this, vm, ::notify) }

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

    /** Handles the answer to the running command instead of [handle]; null when it failed. */
    private var onReply: ((String?) -> Unit)? = null
    private var gallery: PhotoGallery? = null
    private var moodTest: MoodTest? = null
    private var reconnect: Runnable? = null  // set while the Pi installs an update
    private var preview: CapturePreview? = null

    private val askPermission = registerForActivityResult(RequestPermission()) { granted ->
        if (granted) connectLastOrPick() else notify(getString(R.string.no_permission))
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        ui = ActivityMainBinding.inflate(layoutInflater)
        setContentView(ui.root)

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
        moodTest?.close()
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
                row.findViewById<TextView>(R.id.detail).text = details(face)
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

    private fun showMenu() {
        val sheet = GlassSheet(this, ui.root)
        menuPage(sheet)
    }

    /** What people need often. Everything else is one step further, in the settings. */
    private fun menuPage(sheet: GlassSheet): Unit = sheet.page(getString(R.string.menu)) {
        val ready = reader != null && busyText == null
        if (ready) tiles(
            Item(R.drawable.ic_camera, R.string.camera_short) { openCamera() },
            Item(R.drawable.ic_mood, R.string.mood_test, next = true) { moodPage(sheet) },
            Item(R.drawable.ic_wifi, R.string.wifi_short) { send("WIFI_LIST", getString(R.string.busy_scan)) },
            Item(R.drawable.ic_distance, R.string.scan_distance) { send("DISTANCE") },
        )
        val settings = Item(R.drawable.ic_settings, R.string.settings, next = true) { settingsPage(sheet) }
        if (reader == null) group(
            Item(R.drawable.ic_bluetooth, R.string.choose_device) { pickDeviceOrAsk() }, settings)
        else group(settings)
        if (ready) group(Item(R.drawable.ic_power, R.string.shutdown, danger = true) { confirmShutdown() })
    }

    private fun settingsPage(sheet: GlassSheet) =
        sheet.page(getString(R.string.settings), back = { menuPage(sheet) }) {
            val ready = reader != null && busyText == null
            val version = packageManager.getPackageInfo(packageName, 0).versionName.orEmpty()
            val app = Item(R.drawable.ic_phone, R.string.update_app, detail = version) { updater.check() }
            if (ready) {
                group(R.string.updates, Item(R.drawable.ic_update, R.string.update_pi) { askPiUpdate() }, app)
                group(R.string.known_people,
                    Item(R.drawable.ic_undo, R.string.rollback) { send("ROLLBACK") },
                    Item(R.drawable.ic_delete, R.string.deleted_people) { showDeletedPeople() })
            } else group(R.string.updates, app)
            group(R.string.general,
                Item(R.drawable.ic_language, R.string.language,
                    detail = getString(if (isEnglish()) R.string.lang_en else R.string.lang_tr)) { chooseLanguage() },
                Item(R.drawable.ic_log, R.string.log) { showLog() })
        }

    private fun moodPage(sheet: GlassSheet) =
        sheet.page(getString(R.string.mood_test), back = { menuPage(sheet) }) {
            group(
                Item(R.drawable.ic_mood, R.string.mood_start) {
                    askName(R.string.mood_test, R.string.mood_begin, getString(R.string.mood_help), "") {
                        moodTest = MoodTest(this@MainActivity, it)
                    }
                },
                Item(R.drawable.ic_results, R.string.mood_results) { MoodTest.showResults(this@MainActivity) })
        }

    private fun openCamera() = withPi { pi ->
        if (pi == null) notify(getString(R.string.camera_no_wifi))
        else startActivity(Intent(this, CamActivity::class.java).putExtra("ip", pi.ip).putExtra("key", pi.key))
    }

    private fun chooseLanguage() {
        val names = arrayOf(getString(R.string.lang_tr), getString(R.string.lang_en))
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.language)
            .setSingleChoiceItems(names, if (isEnglish()) 1 else 0) { dialog, i ->
                dialog.dismiss()
                setLanguage(if (i == 1) "en" else "tr")
            }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }

    private fun showLog() {
        val logView = TextView(this).apply {
            text = history.toString()
            setTextIsSelectable(true)
            val pad = (20 * resources.displayMetrics.density).toInt()
            setPadding(pad, 0, pad, 0)
        }
        MaterialAlertDialogBuilder(this).setTitle(R.string.log).setView(logView)
            .setPositiveButton(R.string.close, null).show()
    }

    private fun showPerson(face: Face) = GlassSheet(this, ui.root).page(face.name, details(face)) {
        group(
            Item(R.drawable.ic_photo, R.string.photos) { openPhotos(face.name) },
            Item(R.drawable.ic_edit, R.string.rename_face) {
                askName(R.string.rename_face, R.string.save, null, face.name) { send("RENAME ${face.name} $it") }
            },
            Item(R.drawable.ic_voice, R.string.voice) { send("VOICE ${face.name}") })
        group(Item(R.drawable.ic_delete, R.string.delete_face, danger = true) { confirmDelete(face) })
    }

    private fun details(face: Face) = resources.getQuantityString(R.plurals.detail, face.photos, face.photos,
        getString(if (face.hasVoice) R.string.voice_yes else R.string.voice_no))

    private fun confirmDelete(face: Face) {
        val d = MaterialAlertDialogBuilder(this)
            .setTitle(getString(R.string.confirm_delete, face.name))
            .setMessage(R.string.confirm_delete_msg)
            .setNegativeButton(R.string.cancel, null)
            .setNeutralButton(R.string.forget) { _, _ ->
                confirmDanger(getString(R.string.confirm_forget, face.name),
                    getString(R.string.confirm_forget_msg), R.string.forget) { send("FORGET ${face.name}") }
            }
            .setPositiveButton(R.string.delete_face) { _, _ -> send("DELETE ${face.name}") }
            .show()
        d.getButton(android.content.DialogInterface.BUTTON_POSITIVE)
            .setTextColor(ContextCompat.getColor(this, R.color.danger))
    }

    // ---------------------------------------------------------------- Pi update

    private fun askPiUpdate() = withPi { pi ->
        if (pi == null) notify(getString(R.string.update_pi_no_wifi))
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

    private fun confirmShutdown() = confirmDanger(getString(R.string.confirm_shutdown),
        getString(R.string.confirm_shutdown_msg), R.string.shutdown) { send("SHUTDOWN") }

    fun confirmDanger(title: String, message: String, button: Int, action: () -> Unit) {
        MaterialAlertDialogBuilder(this)
            .setTitle(title)
            .setMessage(message)
            .setNegativeButton(R.string.cancel, null)
            .setPositiveButton(button) { _, _ -> action() }
            .show()
            .getButton(android.content.DialogInterface.BUTTON_POSITIVE)
            .setTextColor(ContextCompat.getColor(this, R.color.danger))
    }

    /** People who were deleted but are still in the Pi's backups. */
    private fun showDeletedPeople() = ask("DELETED") { reply ->
        val names = JSONObject(reply).getJSONArray("names").let { a -> (0 until a.length()).map(a::getString) }
        if (names.isEmpty()) notify(getString(R.string.deleted_none))
        else confirmDanger(getString(R.string.deleted_people),
            getString(R.string.deleted_msg, names.joinToString(", ")), R.string.forget) { send("FORGET_DELETED") }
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

    // ---------------------------------------------------------------- Questions to the Pi

    /** Sends [cmd] and gives the answer to [next]. Without [failed], errors are shown as usual. */
    fun ask(
        cmd: String,
        busy: String = getString(R.string.busy),
        failed: ((String) -> Unit)? = null,
        next: (String) -> Unit,
    ) {
        if (reader == null || busyText != null) return
        onReply = { reply ->
            when {
                reply == null -> {}
                reply.startsWith("OK") -> next(reply.removePrefix("OK").trim())
                else -> {
                    val error = getString(R.string.failed, reply.removePrefix("ERR "))
                    if (failed != null) failed(error) else notify(error)
                }
            }
        }
        send(cmd, busy)
    }

    private fun withStatus(next: (JSONObject) -> Unit) = ask("STATUS") { next(JSONObject(it)) }

    /** Gives the Pi's web server to [next], or null if the Pi has no Wi-Fi. */
    private fun withPi(next: (PiWeb?) -> Unit) = withStatus {
        val ip = it.optString("ip")
        next(if (ip.isBlank()) null else PiWeb(ip, it.optString("key")))
    }

    private fun openPhotos(name: String) = withPi { pi ->
        if (pi == null) notify(getString(R.string.camera_no_wifi))
        else gallery = PhotoGallery(this, pi, name, ::notify,
            onAdd = { takePhotos("ADD_PHOTO", name) }, onDeleted = { send("LIST") })
    }

    /** ENROLL or ADD_PHOTO, showing what the camera sees until the Pi answers. */
    private fun takePhotos(cmd: String, name: String) = withPi { pi ->
        closePreview()
        preview = CapturePreview(this, name, pi)
        send("$cmd $name", getString(R.string.busy_add))
    }

    private fun closePreview() {
        preview?.close()
        preview = null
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
        val next = onReply.also { onReply = null }
        if (cmd != "STATUS") closePreview()
        if (reply == null) return drop(s, getString(R.string.lost))
        if (cmd != "STATUS") history.appendLine(reply)  // STATUS contains the camera key
        busyText = null
        if (next != null) {
            try { next(reply) }
            catch (e: org.json.JSONException) { notify(getString(R.string.failed, reply)) }
        } else if (!reply.startsWith("OK")) {
            notify(getString(R.string.failed, reply.removePrefix("ERR ")))
        } else if (cmd == "LIST") {
            try { showFaces(reply.removePrefix("OK ")) }
            catch (e: org.json.JSONException) { notify(getString(R.string.failed, reply)) }
        } else if (cmd == "WIFI_LIST") {
            try { showNetworks(JSONObject(reply.removePrefix("OK "))) }
            catch (e: org.json.JSONException) { notify(getString(R.string.failed, reply)) }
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
            gallery?.takeIf { it.isShowing }?.load(retries = 15)
            return send("LIST")
        } else if (cmd.startsWith("DELETE ") || cmd.startsWith("RENAME ")) {
            Snackbar.make(ui.root, R.string.done, 8_000).setAnchorView(ui.btnAdd)
                .setAction(R.string.undo) { if (reader != null && busyText == null) send("ROLLBACK") }.show()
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
        onReply = null
        moodTest?.close()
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
