package com.subhashh.lumen.ai

import android.app.job.JobParameters
import android.app.job.JobService
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.Build
import android.util.Log
import androidx.annotation.RequiresApi
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch

/** Android 14+ user-initiated transfer, bound to the network provided by JobScheduler. */
@RequiresApi(Build.VERSION_CODES.UPSIDE_DOWN_CAKE)
class ModelDownloadJob : JobService() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var transfer: Job? = null
    private var transferGeneration: Long? = null

    override fun onStartJob(params: JobParameters): Boolean {
        val generation = params.extras.getLong(ModelDownloads.GenerationKey)
        if (!ModelDownloads.current(this, generation)) return false
        val (first, firstDone, firstTotal) = ModelDownloads.first(this) ?: return false
        notify(params, DownloadNotification.build(this, first, firstDone, firstTotal))
        val caps = getSystemService(ConnectivityManager::class.java).getNetworkCapabilities(params.network)
        Log.i(ModelDownloader.Tag, "job start generation=$generation wifi=${caps?.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)} cellular=${caps?.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR)} vpn=${caps?.hasTransport(NetworkCapabilities.TRANSPORT_VPN)} validated=${caps?.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)}")
        transferGeneration = generation
        transfer = scope.launch {
            val retry = ModelDownloads.runScheduled(
                this@ModelDownloadJob, generation, params.network,
                onTransferred = { bytes -> updateTransferredNetworkBytes(params, bytes, 0) },
            ) { pack, done, total ->
                notify(params, DownloadNotification.build(this@ModelDownloadJob, pack, done, total))
            }
            currentCoroutineContext().ensureActive()
            if (ModelDownloads.current(this@ModelDownloadJob, generation)) {
                Log.i(ModelDownloader.Tag, "job finished generation=$generation retry=${retry == true}")
                jobFinished(params, retry == true)
            }
        }
        return true
    }

    override fun onStopJob(params: JobParameters): Boolean {
        val generation = params.extras.getLong(ModelDownloads.GenerationKey)
        if (generation == transferGeneration) transfer?.cancel()
        val retry = params.stopReason != JobParameters.STOP_REASON_CANCELLED_BY_APP && ModelDownloads.current(this, generation)
        Log.i(ModelDownloader.Tag, "job stop generation=$generation reason=${params.stopReason} retry=$retry")
        if (retry) ModelDownloads.paused(this, generation)
        return retry
    }

    override fun onNetworkChanged(params: JobParameters) = Unit

    override fun onDestroy() {
        scope.cancel()
        super.onDestroy()
    }

    private fun notify(params: JobParameters, notification: android.app.Notification) =
        setNotification(params, DownloadNotification.Id, notification, JOB_END_NOTIFICATION_POLICY_REMOVE)
}
