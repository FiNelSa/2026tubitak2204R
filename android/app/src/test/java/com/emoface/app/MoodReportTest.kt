package com.emoface.app

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class MoodReportTest {

    private val names = linkedMapOf("happy" to "Mutlu", "sad" to "Üzgün", "neutral" to "Normal", "angry" to "Kızgın")

    @Test fun listsRightAnswersAndMistakes() {
        val r = JSONObject("""{"tests":5,"right":3,"people":2,"sure":4,"sure_right":3,"limit":50.0,
            "said":{"happy":{"happy":2},"sad":{"angry":1,"neutral":1,"sad":1}}}""")
        val text = MoodTest.report(r, names) { it.joinToString(" ") }
        assertEquals("5 2 3 60 50 3 4 75\n\nMutlu: 2/2\nÜzgün: 1/3 (", text!!.substringBefore("Normal 1").substringBefore("Kızgın 1"))
    }

    @Test fun nothingMeasuredYet() {
        val r = JSONObject("""{"tests":0,"right":0,"people":0,"sure":0,"sure_right":0,"limit":50.0,"said":{}}""")
        assertNull(MoodTest.report(r, names) { "" })
    }
}
