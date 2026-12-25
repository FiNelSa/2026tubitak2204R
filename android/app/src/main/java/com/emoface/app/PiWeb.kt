package com.emoface.app

import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL

/** The Pi's web server: camera and photos. The [key] comes over Bluetooth (STATUS),
 *  so other devices on the same Wi-Fi cannot use it. */
class PiWeb(val ip: String, val key: String) {

    fun open(path: String, method: String = "GET"): HttpURLConnection {
        val conn = URL("http://$ip:8080$path").openConnection() as HttpURLConnection
        conn.requestMethod = method
        conn.setRequestProperty("X-Key", key)
        conn.connectTimeout = 3000
        conn.readTimeout = 10000
        conn.useCaches = false
        return conn
    }

    fun get(path: String) = request(path, "GET")

    fun delete(path: String) { request(path, "DELETE") }

    private fun request(path: String, method: String): ByteArray {
        val conn = open(path, method)
        try {
            if (conn.responseCode !in 200..299) throw IOException("HTTP ${conn.responseCode}")
            return conn.inputStream.use { it.readBytes() }
        } finally {
            conn.disconnect()
        }
    }
}
