package io.github.benjaminyy.fer

import android.app.Activity
import android.webkit.WebView
import android.webkit.WebViewClient
import android.webkit.WebResourceRequest
import androidx.appcompat.app.AlertDialog
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/** Offline report viewer and backwards-compatible archive; old reports are never rewritten. */
class ReviewStudio(private val activity: Activity, private val share: (File)->Unit) {
    fun report(data: String): String = activity.assets.open("report.html").bufferedReader(Charsets.UTF_8).use { it.readText() }
        .replace("__PAYLOAD__", data.replace("</", "<\\/"))

    private fun viewer(title: String, html: String, folder: File? = null, open: ((Int)->Unit)? = null) {
        val web = WebView(activity).apply {
            settings.javaScriptEnabled = true
            settings.allowFileAccess = false; settings.allowContentAccess = false
            settings.blockNetworkLoads = true
            setBackgroundColor(android.graphics.Color.TRANSPARENT)
            webViewClient = object: WebViewClient() {
                override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
                    val url=request.url
                    if(url.scheme=="emx") url.lastPathSegment?.toIntOrNull()?.let { open?.invoke(it) }
                    return true
                }
            }
            loadDataWithBaseURL("https://emonexus.local/",html.replace("</style>",".tools{display:none}</style>"),"text/html","UTF-8",null)
        }
        val d = AlertDialog.Builder(activity).setTitle(title).setView(web).setNegativeButton("完成",null)
        if(folder!=null)d.setPositiveButton("导出报告") { _,_->share(folder) }
        val dialog=d.create()
        dialog.setOnDismissListener { web.destroy() }
        dialog.show()
        dialog.window?.setLayout(-1,(activity.resources.displayMetrics.heightPixels*.88f).toInt())
    }

    fun review(log: SessionLog, folder: File? = null) = viewer("时间轴回看", report(log.json()), folder)

    fun archive() {
        val folders=(File(activity.filesDir,"reports").listFiles()?.filter { File(it,"data.json").isFile } ?: emptyList())
            .sortedByDescending { it.name }.take(200)
        val valid=folders.mapNotNull { dir -> runCatching { dir to JSONObject(File(dir,"data.json").readText()) }.getOrNull() }
        val records=JSONArray(valid.map { (_,o)->o })
        val html="""<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1"><meta charset="utf-8">
            <style>:root{--bg:#f5f5f7;--card:#fff;--ink:#1d1d1f;--muted:#86868b;--line:#e9e9ed;--accent:#7568dc}*{box-sizing:border-box}body{margin:0;padding:20px;background:var(--bg);color:var(--ink);font:15px -apple-system,system-ui,sans-serif}section{background:var(--card);border-radius:22px;padding:20px;margin:12px 0}h1{font-size:30px;margin:6px 0}small,p{color:var(--muted)}a{color:var(--accent);text-decoration:none}label{display:flex;gap:12px;align-items:center;padding:15px 0;border-bottom:1px solid var(--line)}input{accent-color:var(--accent)}b{display:block;margin:4px 0}table{width:100%;border-collapse:collapse}td{padding:10px 2px;border-bottom:1px solid var(--line)}@media(prefers-color-scheme:dark){:root{--bg:#000;--card:#1c1c1e;--ink:#f5f5f7;--muted:#98989d;--line:#2c2c2e;--accent:#a79bff}}</style>
            <small>REVIEW STUDIO</small><h1>观察，在此汇合</h1><section id="overview"></section><section><b>两次观察对比</b><p>选择两份记录，查看七类平均得分的变化。</p><div id="compare"></div></section><section id="list"></section>
            <script type="application/json" id="data">${records.toString().replace("</","<\\/")}</script><script>
            const records=JSON.parse(document.getElementById('data').textContent),C=['anger','disgust','fear','happiness','sadness','surprise','neutral'],Z=['生气','厌恶','恐惧','开心','悲伤','惊讶','平静'];
            const esc=s=>String(s).replace(/[&<>\"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',"'":'&#39;'}[c]));
            function means(o){let p=o.mean_probabilities||o.summary?.means||[],classes=o.classes||C,q=C.map(c=>p[classes.indexOf(c)]||0),s=q.reduce((a,b)=>a+b,0);return q.map(v=>s?v/s:0)}
            let recent=records.filter(o=>Date.now()-Date.parse(o.started.replace(' ','T'))<7*864e5),avg=C.map((_,i)=>recent.reduce((a,o)=>a+means(o)[i],0)/Math.max(1,recent.length)),top=avg.indexOf(Math.max(...avg));
            document.getElementById('overview').innerHTML='<small>近七天</small><h1>'+recent.length+' 次观察</h1><p>主要表情 · '+(recent.length?Z[top]:'—')+'　 / 　全部 '+records.length+' 份记录</p>';
            document.getElementById('list').innerHTML=records.length?records.map((o,i)=>'<label><input type="checkbox" value="'+i+'" onchange="compare()"><div><small>'+esc(o.started)+'</small><b>'+esc(o.title||'观察手记')+'</b><a href="emx://session/'+i+'">打开记录 ↗</a></div></label>').join(''):'<p>暂无记录</p>';
            function compare(){let selected=[...document.querySelectorAll('input:checked')];if(selected.length>2){selected[0].checked=false;selected.shift()}if(selected.length<2){document.getElementById('compare').textContent='';return}let a=means(records[+selected[0].value]),b=means(records[+selected[1].value]);document.getElementById('compare').innerHTML='<table><tr><td>表情</td><td>记录 A</td><td>记录 B</td><td>差值</td></tr>'+C.map((_,i)=>'<tr><td>'+Z[i]+'</td><td>'+(100*a[i]).toFixed(1)+'%</td><td>'+(100*b[i]).toFixed(1)+'%</td><td>'+((b[i]-a[i])*100).toFixed(1)+'</td></tr>').join('')+'</table>'}
            </script>""".trimIndent()
        viewer("回顾",html,open={ index -> valid.getOrNull(index)?.let { (dir,o)->viewer("观察手记",report(o.toString()),dir) } })
    }
}
