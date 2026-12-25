package com.emoface.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.LinearGradient
import android.graphics.Outline
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Shader
import android.view.View
import android.view.ViewGroup
import android.view.ViewOutlineProvider
import android.view.ViewTreeObserver
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.graphics.Insets
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.widget.NestedScrollView
import com.google.android.material.bottomsheet.BottomSheetBehavior
import com.google.android.material.bottomsheet.BottomSheetDialog

/** A floating bottom sheet made of glass: it shows what is behind it, blurred.
 *  Only the sheet is glass; the buttons on it are plain so they stay readable.
 *  Call [page] to fill it, also to go to another page. */
class GlassSheet(private val activity: AppCompatActivity, behind: View) {

    /** [next]: opens another page, so the sheet stays and the row gets an arrow. */
    class Item(
        val icon: Int,
        val label: Int,
        val detail: String = "",
        val danger: Boolean = false,
        val next: Boolean = false,
        val action: () -> Unit,
    )

    private val density = activity.resources.displayMetrics.density
    private val dialog = BottomSheetDialog(activity, R.style.GlassSheet)
    private val content = LinearLayout(activity).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(dp(12), 0, dp(12), dp(16))
    }

    init {
        val glass = GlassLayout(activity, behind)
        glass.addView(NestedScrollView(activity).apply { addView(content) })
        val outer = FrameLayout(activity).apply { addView(glass) }
        val margin = dp(10)
        outer.setPadding(margin, 0, margin, margin)
        ViewCompat.setOnApplyWindowInsetsListener(outer) { v, insets ->
            val bars: Insets = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            v.setPadding(margin, bars.top, margin, maxOf(margin, bars.bottom))
            insets
        }
        dialog.setContentView(outer)
        dialog.behavior.skipCollapsed = true
        dialog.behavior.state = BottomSheetBehavior.STATE_EXPANDED
    }

    private fun dp(v: Int) = (v * density).toInt()

    fun page(title: String, subtitle: String = "", back: (() -> Unit)? = null, build: GlassSheet.() -> Unit) {
        content.removeAllViews()
        val header = activity.layoutInflater.inflate(R.layout.sheet_header, content, false)
        header.findViewById<TextView>(R.id.sheet_title).text = title
        header.findViewById<TextView>(R.id.sheet_subtitle).apply {
            text = subtitle
            visibility = if (subtitle.isEmpty()) View.GONE else View.VISIBLE
        }
        header.findViewById<View>(R.id.sheet_back).apply {
            visibility = if (back == null) View.GONE else View.VISIBLE
            setOnClickListener { back?.invoke() }
        }
        header.findViewById<View>(R.id.sheet_close).setOnClickListener { dialog.dismiss() }
        content.addView(header)
        build()
        if (dialog.isShowing) {
            content.alpha = 0f
            content.animate().alpha(1f).setDuration(180).start()
        } else dialog.show()
    }

    /** Large buttons, two in a row (four when there is room). The first one is the most important. */
    fun tiles(vararg items: Item) {
        val columns = if (activity.resources.configuration.screenWidthDp >= 600) 4 else 2
        for ((r, line) in items.toList().chunked(columns).withIndex()) {
            val row = LinearLayout(activity)
            for ((c, item) in line.withIndex()) {
                val main = r == 0 && c == 0
                val tile = activity.layoutInflater.inflate(R.layout.sheet_tile, row, false)
                tile.setBackgroundResource(if (main) R.drawable.sheet_tile_main else R.drawable.sheet_tile)
                bind(tile, item, if (main) android.R.color.white else R.color.accent)
                if (main) tile.findViewById<TextView>(R.id.label)
                    .setTextColor(ContextCompat.getColor(activity, android.R.color.white))
                row.addView(tile)
            }
            content.addView(row)
        }
    }

    fun group(vararg items: Item) = group(null, *items)

    fun group(header: Int?, vararg items: Item) {
        if (header != null) content.addView(TextView(activity).apply {
            setText(header)
            textSize = 13f
            setTextColor(ContextCompat.getColor(activity, R.color.secondary))
            setPadding(dp(20), dp(16), dp(20), 0)
            ViewCompat.setAccessibilityHeading(this, true)
        })
        val box = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundResource(R.drawable.sheet_group)
            clipToOutline = true
        }
        for ((i, item) in items.withIndex()) {
            if (i > 0) box.addView(View(activity).apply {
                setBackgroundColor(ContextCompat.getColor(activity, R.color.sheet_line))
            }, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 1).apply { marginStart = dp(56) })
            val row = activity.layoutInflater.inflate(R.layout.sheet_row, box, false)
            bind(row, item, if (item.danger) R.color.danger else R.color.accent)
            if (item.danger) row.findViewById<TextView>(R.id.label)
                .setTextColor(ContextCompat.getColor(activity, R.color.danger))
            row.findViewById<TextView>(R.id.detail).text = item.detail
            if (item.next) row.findViewById<View>(R.id.chevron).visibility = View.VISIBLE
            box.addView(row)
        }
        content.addView(box, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
        ).apply { setMargins(dp(4), dp(8), dp(4), dp(4)) })
    }

    private fun bind(view: View, item: Item, tint: Int) {
        view.findViewById<ImageView>(R.id.icon).apply {
            setImageResource(item.icon)
            setColorFilter(ContextCompat.getColor(activity, tint))
        }
        view.findViewById<TextView>(R.id.label).setText(item.label)
        view.setOnClickListener {
            if (!item.next) dialog.dismiss()
            item.action()
        }
        // One element for screen readers, announced as a button.
        ViewCompat.setAccessibilityDelegate(view, object : androidx.core.view.AccessibilityDelegateCompat() {
            override fun onInitializeAccessibilityNodeInfo(
                host: View, info: androidx.core.view.accessibility.AccessibilityNodeInfoCompat
            ) {
                super.onInitializeAccessibilityNodeInfo(host, info)
                info.className = android.widget.Button::class.java.name
            }
        })
    }
}

/** Draws a blurred picture of [behind] under its children, tinted, with a light rim.
 *  A picture instead of Android's own window blur: that needs Android 12 and is off on many phones. */
private class GlassLayout(context: Context, behind: View) : FrameLayout(context) {

    private val radius = 34 * resources.displayMetrics.density
    private val picture = blurred(behind)
    private val origin = IntArray(2).also(behind::getLocationOnScreen)
    private val here = IntArray(2)
    private val drawnAt = IntArray(2)
    private val shape = Path()
    private val box = RectF()
    private val glass = Paint(Paint.FILTER_BITMAP_FLAG).apply {
        // Livelier colours, like light passing through real glass.
        colorFilter = ColorMatrixColorFilter(ColorMatrix().apply { setSaturation(1.4f) })
    }
    private val tint = ContextCompat.getColor(context, R.color.sheet_tint)
    private val rim = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * resources.displayMetrics.density
    }

    /** The picture must stay in place while the sheet is dragged. */
    private val follow = ViewTreeObserver.OnPreDrawListener {
        getLocationOnScreen(here)
        if (!here.contentEquals(drawnAt)) invalidate()
        true
    }

    init {
        setWillNotDraw(false)
        clipToOutline = true
        outlineProvider = object : ViewOutlineProvider() {
            override fun getOutline(view: View, outline: Outline) =
                outline.setRoundRect(0, 0, view.width, view.height, radius)
        }
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        viewTreeObserver.addOnPreDrawListener(follow)
    }

    override fun onDetachedFromWindow() {
        viewTreeObserver.removeOnPreDrawListener(follow)
        super.onDetachedFromWindow()
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        val edge = rim.strokeWidth / 2
        box.set(edge, edge, w - edge, h - edge)
        shape.reset()
        shape.addRoundRect(box, radius - edge, radius - edge, Path.Direction.CW)
        rim.shader = LinearGradient(0f, 0f, 0f, h.toFloat(), ContextCompat.getColor(context, R.color.rim_top),
            ContextCompat.getColor(context, R.color.rim_bottom), Shader.TileMode.CLAMP)
    }

    override fun onDraw(canvas: Canvas) {
        getLocationOnScreen(here)
        here.copyInto(drawnAt)
        if (picture != null) {
            val save = canvas.save()
            canvas.translate((origin[0] - here[0]).toFloat(), (origin[1] - here[1]).toFloat())
            canvas.scale(SHRINK.toFloat(), SHRINK.toFloat())
            canvas.drawBitmap(picture, 0f, 0f, glass)
            canvas.restoreToCount(save)
        }
        canvas.drawColor(tint)
    }

    override fun dispatchDraw(canvas: Canvas) {
        super.dispatchDraw(canvas)
        canvas.drawPath(shape, rim)
    }

    private companion object {
        /** The picture is this much smaller; that already does most of the blurring. */
        const val SHRINK = 10

        fun blurred(view: View): Bitmap? {
            // One more pixel each way, so the last row and column are covered too.
            val (w, h) = view.width / SHRINK + 1 to view.height / SHRINK + 1
            if (view.width == 0 || view.height == 0) return null
            val picture = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(picture)
            canvas.scale(1f / SHRINK, 1f / SHRINK)
            view.draw(canvas)
            var from = IntArray(w * h)
            picture.getPixels(from, 0, w, 0, 0, w, h)
            var to = IntArray(w * h)
            // Three box blurs in each direction look like a real (Gaussian) one.
            repeat(3) {
                blurLines(from, to, w, h, 1, w); from = to.also { to = from }
                blurLines(from, to, h, w, w, 1); from = to.also { to = from }
            }
            picture.setPixels(from, 0, w, 0, 0, w, h)
            return picture
        }

        /** Averages each pixel with its neighbours along [count] lines of [length] pixels. */
        fun blurLines(from: IntArray, to: IntArray, length: Int, count: Int, step: Int, lineStep: Int) {
            val reach = 7
            for (line in 0 until count) for (i in 0 until length) {
                var r = 0; var g = 0; var b = 0
                for (k in -reach..reach) {
                    val c = from[line * lineStep + (i + k).coerceIn(0, length - 1) * step]
                    r += c shr 16 and 255; g += c shr 8 and 255; b += c and 255
                }
                val n = 2 * reach + 1
                to[line * lineStep + i * step] = (255 shl 24) or (r / n shl 16) or (g / n shl 8) or (b / n)
            }
        }
    }
}
