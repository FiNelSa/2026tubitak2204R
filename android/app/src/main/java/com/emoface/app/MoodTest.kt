package com.emoface.app

import android.content.Intent
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AlertDialog
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import org.json.JSONObject

/** Asks [person] to make each expression and lets the Pi measure it, to find out
 *  how often the glasses are right. The Pi stores the results, never pictures. */
class MoodTest(private val activity: MainActivity, private val person: String) {

    private var step = 0
    private val names = activity.resources.getStringArray(R.array.mood_names)
    private val dialog: AlertDialog = MaterialAlertDialogBuilder(activity)
        .setTitle(" ")
        .setMessage(" ")
        .setCancelable(false)
        .setNegativeButton(R.string.close, null)
        .setPositiveButton(R.string.mood_measure, null)
        .show()
    private val button: Button = dialog.getButton(AlertDialog.BUTTON_POSITIVE)
    private val text: TextView = dialog.findViewById(android.R.id.message)!!

    init {
        text.textSize = 18f
        text.minLines = 4
        showStep()
    }

    fun close() = dialog.dismiss()

    private fun showStep() {
        dialog.setTitle(activity.getString(R.string.mood_step, person, step + 1, KEYS.size))
        text.text = activity.getString(R.string.mood_make, names[step])
        button.setText(R.string.mood_measure)
        button.isEnabled = true
        button.setOnClickListener { measure() }
    }

    private fun measure() {
        button.isEnabled = false
        val task = text.text
        text.text = activity.getString(R.string.mood_hold, names[step])
        activity.ask("MOOD_TEST ${KEYS[step]} $person", failed = {
            text.text = activity.getString(R.string.mood_retry, it, task)
            button.isEnabled = true
        }) { reply ->
            val r = JSONObject(reply)
            text.text = activity.getString(
                if (r.getBoolean("right")) R.string.mood_right else R.string.mood_wrong,
                name(r.getString("measured")), r.getInt("confidence"))
            button.isEnabled = true
            if (++step < KEYS.size) {
                button.setText(R.string.mood_next)
                button.setOnClickListener { showStep() }
            } else {
                button.setText(R.string.mood_results)
                button.setOnClickListener { close(); showResults(activity) }
            }
        }
    }

    private fun name(key: String) = names.getOrElse(KEYS.indexOf(key)) { key }

    companion object {
        /** The Pi's names, in the order of R.array.mood_names. */
        private val KEYS = listOf("happy", "sad", "angry", "surprise", "fear", "disgust", "neutral")

        fun showResults(activity: MainActivity) = activity.ask("MOOD_RESULTS") { reply ->
            val names = activity.resources.getStringArray(R.array.mood_names)
            val report = report(JSONObject(reply), KEYS.zip(names).toMap(),
                { activity.getString(R.string.mood_summary, *it) })
            val builder = MaterialAlertDialogBuilder(activity).setTitle(R.string.mood_results)
                .setNegativeButton(R.string.close, null)
            if (report == null) builder.setMessage(R.string.mood_none)
            else builder.setMessage(report)
                .setPositiveButton(R.string.share) { _, _ ->
                    activity.startActivity(Intent.createChooser(
                        Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, report), null))
                }
                .setNeutralButton(R.string.mood_clear) { _, _ ->
                    activity.confirmDanger(activity.getString(R.string.mood_clear),
                        activity.getString(R.string.mood_clear_msg), R.string.delete_face) {
                        activity.ask("MOOD_CLEAR") { }
                    }
                }
            builder.show()
        }

        /** Readable results, or null when nothing was measured. No Android parts, so it can be tested. */
        fun report(r: JSONObject, names: Map<String, String>, summary: (Array<Any>) -> String): String? {
            val tests = r.getInt("tests")
            if (tests == 0) return null
            fun percent(part: Int, all: Int) = if (all == 0) 0 else Math.round(100f * part / all)
            val (right, sure, sureRight) = listOf("right", "sure", "sure_right").map(r::getInt)
            val lines = names.mapNotNull { (key, name) ->
                val said = r.getJSONObject("said").optJSONObject(key) ?: return@mapNotNull null
                val counts = said.keys().asSequence().associateWith(said::getInt)
                val wrong = counts.filterKeys { it != key }.entries.sortedByDescending { it.value }
                    .joinToString(", ") { "${names[it.key]} ${it.value}" }
                "$name: ${counts[key] ?: 0}/${counts.values.sum()}" + if (wrong.isEmpty()) "" else " ($wrong)"
            }
            return summary(arrayOf(tests, r.getInt("people"), right, percent(right, tests),
                r.getInt("limit"), sureRight, sure, percent(sureRight, sure))) + "\n\n" + lines.joinToString("\n")
        }
    }
}
