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
            <style>:root{--bg:#f4f5fb;--card:#fff;--card2:#eceefa;--ink:#262b45;--muted:#7f86a0;--line:#e3e5f0;--accent:#6366d9;--soft:rgba(99,102,217,.12)}*{box-sizing:border-box}body{margin:0;padding:18px;background:var(--bg);color:var(--ink);font:15px -apple-system,system-ui,"Noto Sans CJK SC",sans-serif;-webkit-font-smoothing:antialiased}section{background:var(--card);border-radius:22px;padding:18px 20px;margin:12px 0}h1{font-size:28px;margin:4px 0;letter-spacing:-.02em}small,p{color:var(--muted)}small.k{color:var(--accent);font-weight:600;letter-spacing:.06em}a{color:var(--accent);text-decoration:none;font-weight:600;font-size:14px}label{display:flex;gap:14px;align-items:center;padding:13px 0;border-bottom:1px solid var(--line)}label:last-child{border-bottom:0}input{accent-color:var(--accent);width:20px;height:20px}b{display:block;margin:3px 0}.d{width:40px;height:40px;border-radius:20px;background:var(--card2);display:flex;align-items:center;justify-content:center;font-size:20px;flex:none}.t{flex:1;min-width:0}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td{padding:10px 2px;border-bottom:1px solid var(--line)}tr:first-child td{color:var(--muted);font-size:13px}.empty{text-align:center;padding:26px 8px;color:var(--muted)}.empty i{display:flex;width:60px;height:60px;margin:0 auto 12px;border-radius:30px;background:var(--soft);align-items:center;justify-content:center;font-style:normal;font-size:26px}.chips{display:flex;gap:8px;flex-wrap:wrap}.chip{background:var(--soft);color:var(--accent);border-radius:12px;padding:4px 12px;font-size:13px;font-weight:600}@media(prefers-color-scheme:dark){:root{--bg:#12131c;--card:#1c1e2b;--card2:#262839;--ink:#eceefb;--muted:#9aa0bd;--line:#2d3044;--accent:#8b8ff0;--soft:rgba(139,143,240,.16)}}</style>
            <small class="k">回顾</small><h1>观察，在此汇合</h1><section id="overview"></section><section><b>两次观察对比</b><p>选择两份记录，查看七类平均得分的变化。</p><div id="compare"></div></section><section id="list"></section>
            <script type="application/json" id="data">${records.toString().replace("</","<\\/")}</script><script>
            const records=JSON.parse(document.getElementById('data').textContent),C=['anger','disgust','fear','happiness','sadness','surprise','neutral'],Z=['生气','厌恶','恐惧','开心','悲伤','惊讶','平静'],E=['😠','🤢','😨','😊','😢','😮','😐'];
            const esc=s=>String(s).replace(/[&<>\"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',"'":'&#39;'}[c]));
            function means(o){let p=o.mean_probabilities||o.summary?.means||[],classes=o.classes||C,q=C.map(c=>p[classes.indexOf(c)]||0),s=q.reduce((a,b)=>a+b,0);return q.map(v=>s?v/s:0)}
            let recent=records.filter(o=>Date.now()-Date.parse(o.started.replace(' ','T'))<7*864e5),avg=C.map((_,i)=>recent.reduce((a,o)=>a+means(o)[i],0)/Math.max(1,recent.length)),top=avg.indexOf(Math.max(...avg));
            document.getElementById('overview').innerHTML='<small>近七天</small><h1>'+recent.length+' 次观察</h1><div class="chips"><span class="chip">主要表情 · '+(recent.length?Z[top]:'—')+'</span><span class="chip">全部 '+records.length+' 份记录</span></div>';
            document.getElementById('list').innerHTML=records.length?records.map((o,i)=>{let m=means(o),k=m.indexOf(Math.max(...m)),has=m.some(v=>v>0);return '<label><input type="checkbox" value="'+i+'" onchange="compare()"><span class="d">'+(has?E[k]:'🙂')+'</span><div class="t"><small>'+esc(o.started)+'</small><b>'+esc(o.title||'观察手记')+(has?' · '+Z[k]:'')+'</b><a href="emx://session/'+i+'">打开记录 ›</a></div></label>'}).join(''):'<div class="empty"><i>🗂</i>还没有记录<br><small>停止识别或识别一张照片后，会自动保存观察手记</small></div>';
            function compare(){let selected=[...document.querySelectorAll('input:checked')];if(selected.length>2){selected[0].checked=false;selected.shift()}if(selected.length<2){document.getElementById('compare').textContent='';return}let a=means(records[+selected[0].value]),b=means(records[+selected[1].value]);document.getElementById('compare').innerHTML='<table><tr><td>表情</td><td>记录 A</td><td>记录 B</td><td>差值</td></tr>'+C.map((_,i)=>'<tr><td>'+Z[i]+'</td><td>'+(100*a[i]).toFixed(1)+'%</td><td>'+(100*b[i]).toFixed(1)+'%</td><td>'+((b[i]-a[i])*100).toFixed(1)+'</td></tr>').join('')+'</table>'}
            </script>""".trimIndent()
        viewer("回顾",html,open={ index -> valid.getOrNull(index)?.let { (dir,o)->viewer("观察手记",report(o.toString()),dir) } })
    }
}
