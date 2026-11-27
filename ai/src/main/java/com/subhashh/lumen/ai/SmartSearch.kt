package com.subhashh.lumen.ai

import android.content.Context
import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/** One Smart Search match: a library item, how well it matched, and for videos the best moment. */
data class SmartHit(val mediaId: Long, val score: Float, val atMs: Long)

/** Smart Search's answer: the matches, best first, and an unnamed person they're about, if any. */
data class SmartResult(
    val hits: List<SmartHit>,
    /** A face group, not yet named, that most of the best matches show: Search offers naming it. */
    val unnamedSubject: Person? = null,
)

/** The original answer and the raw visual matches from the same model query. */
data class SmartSourceResult(val combined: SmartResult, val visualHits: List<SmartHit>)

/**
 * Searching by meaning: the query goes through the model's text half (tens of ms) and is
 * compared with every indexed photo and video frame (a flat scan; a few ms per thousand). A
 * video scores as its best-matching frame. The vectors stay in memory between searches and are
 * reloaded only when the index has changed.
 */
@LumenAiEngine
object SmartSearch {
    private val lock = Mutex()
    private var model: AiModel? = null
    private var embedder: OnnxEmbedder? = null
    private var cache: Embeddings? = null
    private var cacheVersion = -1
    private var cacheLoadedAt = 0L

    /**
     * Loads the text model and the vectors ahead of time (Search opening), so the first query
     * doesn't wait for them. Safe to call often.
     */
    suspend fun prepare(context: Context) {
        withContext(Dispatchers.Default) {
            val installed = ModelDownloads.installed(context) ?: return@withContext
            lock.withLock { ready(context, installed).also { embedder?.warmText() } }
            // After an update or a fresh index: suggestions (and Details' "Looks like" words) are
            // worked out in the background. Cheap when they're current.
            background.launch { SearchSuggestions.refreshIfStale(context, installed) }
        }
    }

    private val background = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    /**
     * Best matches first; empty when nothing clears the bar; null when Smart Search isn't set up.
     * Faces sharpen it ([withFaces]) when they're downloaded.
     */
    suspend fun search(context: Context, query: String): SmartResult? =
        searchSources(context, query)?.combined

    /** A single text embedding and vector scan, with optional refinement for named subjects. */
    suspend fun searchSources(context: Context, query: String, refineSubjects: Boolean = true): SmartSourceResult? =
        withContext(Dispatchers.Default) {
            val installed = ModelDownloads.installed(context) ?: return@withContext null
            lock.withLock {
                val start = SystemClock.elapsedRealtime()
                val all = ready(context, installed)
                val loaded = SystemClock.elapsedRealtime()
                if (all.size == 0) return@withContext SmartSourceResult(SmartResult(emptyList()), emptyList())
                val q = embedder!!.embedText(query)
                val embedded = SystemClock.elapsedRealtime()
                val ranked = scored(all, q)
                val visual = cutoff(ranked)
                val result = if (refineSubjects) withFaces(context, all, query, ranked, visual) else SmartResult(visual)
                Log.d(Tag, "${result.hits.size} hits; ready ${loaded - start} ms, text ${embedded - loaded} ms, " +
                    "scan ${SystemClock.elapsedRealtime() - embedded} ms over ${all.size} vectors")
                SmartSourceResult(result, visual)
            }
        }

    /**
     * Who a search is about, from faces. The model knows famous people from the web but not
     * the owner's friends, and ranks look-alikes (other tennis players for "djokovic") close
     * behind the real ones. Face groups tell them apart:
     * - The subject is a person named in the query, or a face group most of the best matches
     *   show ([Dominant] of the top [Top]).
     * - When the model knows the subject (their group dominates): all their photos, by score,
     *   then matches without known faces, by score; matches showing only other people go.
     * - A named person the model doesn't know, alone ("chiara"): only their photos, in the scan's
     *   order. With other words ("chiara beach", "messages with chiara"): [aboutNamed].
     * Otherwise ("bikes"), the matches stay as they are.
     */
    private fun withFaces(context: Context, all: Embeddings, query: String, ranked: List<SmartHit>, matches: List<SmartHit>): SmartResult {
        if (!FaceModel.installed(context)) return SmartResult(matches)
        val people = people(context)
        if (people.isEmpty()) return SmartResult(matches)
        val byMedia = HashMap<Long, MutableList<Person>>()
        for (p in people) for (m in p.mediaIds) byMedia.getOrPut(m) { ArrayList(2) } += p
        val terms = Terms.of(query)
        // Named in the query: a query word (3+ letters) starts a word of their name ("verstappen", "max").
        val named = people.filter { it.name != null }.firstOrNull { p ->
            val words = Terms.of(p.name!!)
            words.isNotEmpty() && words.any { w -> terms.any { t -> t.length >= 3 && w.startsWith(t) } }
        }
        val counts = HashMap<Long, Int>()
        for (hit in matches.take(Top)) byMedia[hit.mediaId]?.forEach { counts.merge(it.id, 1, Int::plus) }
        val ordered = counts.entries.sortedByDescending { it.value }
        val dominant = ordered.firstOrNull()
            ?.takeIf { it.value >= Dominant && it.value >= 2 * (ordered.getOrNull(1)?.value ?: 0) }
            ?.let { e -> people.first { it.id == e.key } }
        val subject = named ?: dominant ?: return SmartResult(matches)
        if (named != null && dominant?.id != named.id) {
            // The model doesn't know this person: their photos, ranked by whatever else was asked.
            val nameWords = Terms.of(named.name!!)
            val (asName, rest) = terms.partition { t -> nameWords.any { it.startsWith(t) } }
            if (rest.isEmpty()) return SmartResult(ranked.filter { it.mediaId in named.mediaIds })
            val order = scored(all, embedder!!.embedText(rest.joinToString(" ")))
            // Asked with other words ("messages with chiara"), it isn't only about their face:
            // their name read in a photo (a chat's title) is about them too, and what matched
            // before they were named must not vanish because they now are.
            val written = runCatching {
                if (OcrModel.installed(context)) TextStore.of(context).search(asName.joinToString(" ")).toSet() else emptySet()
            }.getOrDefault(emptySet())
            val others = matches.filter { hit -> byMedia[hit.mediaId].let { it == null || named in it } }
            val hits = aboutNamed(named.mediaIds + written, order, cutoff(order), others)
            Log.d(Tag, "Named subject: ${named.mediaIds.size} face matches, ${written.size} text matches")
            return SmartResult(hits)
        }
        val theirs = ranked.filter { it.mediaId in subject.mediaIds }
        val unknown = matches.filter { hit -> hit.mediaId !in subject.mediaIds && byMedia[hit.mediaId] == null }
        Log.d(Tag, "Subject matches: ${theirs.size}, " +
            "${unknown.size} without known faces, ${matches.size - unknown.size - matches.count { it.mediaId in subject.mediaIds }} of others dropped")
        return SmartResult(theirs + unknown, unnamedSubject = subject.takeIf { it.name == null })
    }

    /**
     * The order for a named person asked with other words. First what's about them ([theirs]:
     * their face, or their name in the text) and fits the other words ([fitting], best first);
     * then the search's plain matches ([others]), which is all there was before the name meant
     * anyone; last the rest of theirs, by how well it fits ([byRest], everything, best first).
     * Each item once.
     */
    internal fun aboutNamed(theirs: Set<Long>, byRest: List<SmartHit>, fitting: List<SmartHit>, others: List<SmartHit>): List<SmartHit> {
        val seen = HashSet<Long>()
        return (fitting.filter { it.mediaId in theirs } + others + byRest.filter { it.mediaId in theirs }).filter { seen.add(it.mediaId) }
    }

    private var peopleCache: List<Person> = emptyList()
    private var peopleVersion = -1

    /** People from the face store, reloaded when it changes. Call under [lock]. */
    private fun people(context: Context): List<Person> {
        val store = FaceStore.of(context)
        if (store.version != peopleVersion) {
            peopleVersion = store.version
            peopleCache = store.people()
        }
        return peopleCache
    }

    /** Every item ranked, no cutoff (Search Lab's score curves). */
    suspend fun rankedAll(context: Context, query: String): List<SmartHit>? = withContext(Dispatchers.Default) {
        val installed = ModelDownloads.installed(context) ?: return@withContext null
        lock.withLock {
            val all = ready(context, installed)
            if (all.size == 0) return@withContext emptyList()
            scored(all, embedder!!.embedText(query))
        }
    }

    /** The model and vectors for [installed], loading what's missing or stale. Call under [lock]. */
    private fun ready(context: Context, installed: AiModel): Embeddings {
        if (model != installed) {
            embedder?.close()
            embedder = ModelRepair.loading(context) { OnnxEmbedder(installed.dir(context), installed.spec, threads = 4) }
            model = installed
            cache = null
        }
        val store = EmbeddingStore.of(context, installed)
        val now = SystemClock.elapsedRealtime()
        // While indexing runs the index changes every second or so. Catching up is cheap (only
        // the changed items are read), but not free, so new items show up within a few seconds.
        val stale = cacheVersion != store.version && now - cacheLoadedAt > ReloadAfterMs
        if (cache == null || stale) {
            val start = SystemClock.elapsedRealtime()
            // Read before the rows: a write that lands meanwhile is applied again next time,
            // which is harmless (an item's rows are replaced, never added twice).
            val target = store.version
            val current = cache
            val changed = current?.let { store.changedSince(cacheVersion) }
            if (current != null && changed != null && store.update(current, changed)) {
                Log.d(Tag, "Caught up on ${changed.size} items in ${SystemClock.elapsedRealtime() - start} ms (${current.size} rows, ${current.dead} dead)")
            } else {
                cache = null // the old copy can go before the new one is read
                cache = store.loadAll()
                Log.d(Tag, "Loaded ${cache!!.size} vectors in ${SystemClock.elapsedRealtime() - start} ms")
            }
            cacheVersion = target
            cacheLoadedAt = SystemClock.elapsedRealtime()
        }
        return cache!!
    }

    private fun cutoff(ranked: List<SmartHit>): List<SmartHit> {
        if (ranked.isEmpty()) return ranked
        // Scores mean little in absolute terms and differ per model, so keep what's close to
        // the best match: a query with one great hit shows few results, a broad one many.
        val top = ranked.first().score
        val bar = top - Spread * (top - ranked[ranked.size / 2].score)
        return ranked.takeWhile { it.score >= bar }.take(MaxResults)
    }

    /**
     * Each item's best score (and the frame it came from), best first. Works in plain arrays:
     * a library has tens of thousands of rows, and an object or boxed number per row is what
     * used to run the app out of memory.
     */
    internal fun scored(all: Embeddings, q: FloatArray): List<SmartHit> {
        val rows = all.size
        val score = FloatArray(rows)
        all.scores(q, score, rows)
        // An item's live rows sit together (see Embeddings): keep the best row of each run.
        val bestRow = IntArray(rows)
        var items = 0
        var i = 0
        while (i < rows) {
            val id = all.mediaId(i)
            if (id == Embeddings.Dead) { i++; continue }
            var best = i
            var j = i + 1
            while (j < rows && all.mediaId(j) == id) {
                if (score[j] > score[best]) best = j
                j++
            }
            bestRow[items++] = best
            i = j
        }
        // Sort by score with the row in the low bits: one primitive sort, no comparator.
        val keys = LongArray(items) { k ->
            val bits = java.lang.Float.floatToIntBits(score[bestRow[k]])
            val ordered = if (bits < 0) bits xor Int.MAX_VALUE else bits // float order as int order
            (ordered.toLong() shl 32) or (bestRow[k].toLong() and 0xffffffffL)
        }
        keys.sort()
        return List(items) { k ->
            val row = (keys[items - 1 - k] and 0xffffffffL).toInt()
            SmartHit(all.mediaId(row), score[row], all.atMs(row))
        }
    }

    /** Frees the models and vectors (Smart Search removed, or memory is tight). */
    suspend fun release() = lock.withLock {
        embedder?.close()
        embedder = null
        model = null
        cache = null
    }

    /** How far below the best match (as a share of best minus median) results may go. */
    private const val Spread = 0.5f
    private const val MaxResults = 500
    /** How many of the best matches [withFaces] looks at to find who a search is about… */
    private const val Top = 20
    /** …and how many of them must show the same person. */
    private const val Dominant = 8
    private const val ReloadAfterMs = 10_000L
    private const val Tag = "LumenSearch"
}
