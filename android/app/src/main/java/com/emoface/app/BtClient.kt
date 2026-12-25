package com.emoface.app

import android.Manifest
import android.bluetooth.BluetoothDevice
import android.bluetooth.BluetoothSocket
import androidx.annotation.RequiresPermission
import androidx.lifecycle.ViewModel
import java.io.BufferedReader
import java.io.IOException
import java.util.UUID
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

// Fixed service UUID so the app can find "Sosyal Gözlük" by UUID after pairing.
internal val SERVICE_UUID: UUID = UUID.fromString("944f5320-3b8a-11ee-be56-0242ac120002")

data class Face(val name: String, val photos: Int, val hasVoice: Boolean)

/**
 * Owns the Bluetooth connection (socket/reader/device) and its IO thread.
 * Held by [MainViewModel], so the connection survives activity recreation
 * (rotation, language/dark-mode change); the protocol/UI orchestration
 * (send/handle/render) stays in MainActivity and drives this client.
 */
class BtClient {
    var socket: BluetoothSocket? = null
    var reader: BufferedReader? = null
    var deviceName = ""
    var device: BluetoothDevice? = null

    val io: ExecutorService = Executors.newSingleThreadExecutor()

    /** Create a socket for [device], dropping any previous connection first.
     *  Callers must already hold BLUETOOTH_CONNECT (checked in MainActivity). */
    @RequiresPermission(Manifest.permission.BLUETOOTH_CONNECT)
    fun newSocket(device: BluetoothDevice): BluetoothSocket {
        close()
        this.device = device
        val s = device.createRfcommSocketToServiceRecord(SERVICE_UUID)
        socket = s
        return s
    }

    @Synchronized
    fun close() {
        try {
            socket?.close()
        } catch (_: IOException) {
        }
        socket = null
        reader = null
    }

    fun shutdown() {
        close()
        io.shutdown()
    }
}

/** Connection + session state that must survive activity recreation. */
class MainViewModel : ViewModel() {
    val bt = BtClient()
    var faces: List<Face> = emptyList()
    var busyText: String? = null
    var updating = false
    val history = StringBuilder()

    override fun onCleared() {
        bt.shutdown()
        super.onCleared()
    }
}
