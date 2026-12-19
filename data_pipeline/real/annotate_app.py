import argparse, io, json, os, re, shutil, threading, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".heic"}
ARGS = None
LOCK = threading.Lock()
INDEX = []  # [{"name", "lucid", "original"}], in file-name order


# ---------- sign_notes.txt ----------

def read_notes():
    """{image name: [body lines]} and the order the names appear in the file."""
    notes, order, current = {}, [], None
    if not ARGS.notes.exists():
        return notes, order
    for line in ARGS.notes.read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r"(\S.*\.(?:png|jpg|jpeg|heic)):\s*", line, re.IGNORECASE)
        if m:
            current = m.group(1)
            notes[current] = []
            order.append(current)
        elif current is not None and line.strip():
            notes[current].append(line.rstrip())
    return notes, order


def body_to_text(lines):
    """File lines -> comment box text ("- " bullets lose their dash; indented lines stay)."""
    out = []
    for line in lines:
        if line.startswith("- "):
            out.append(line[2:])
        elif line.strip() == "-":
            continue
        else:
            out.append(line)
    return "\n".join(out).strip("\n")


def text_to_body(text):
    """Comment box text -> file lines."""
    lines = []
    for line in text.replace("\r\n", "\n").split("\n"):
        if not line.strip():
            continue
        if line[0] in " \t":
            lines.append(line.rstrip())
        else:
            line = line.strip()
            lines.append(line if line.startswith("- ") else "- " + line.lstrip("-").strip())
    return lines


def write_notes(order, notes):
    """Rewrite the whole file (via a temp file, so a crash never leaves it half-written)."""
    parts = []
    for name in order:
        body = notes.get(name) or ["- "]
        parts.append(name + ":\n" + "\n".join(body) + "\n")
    tmp = ARGS.notes.with_suffix(".tmp")
    tmp.write_text("\n".join(parts), encoding="utf-8")
    if ARGS.notes.exists() and not ARGS.notes.with_suffix(".txt.bak").exists():
        shutil.copy2(ARGS.notes, ARGS.notes.with_suffix(".txt.bak"))
    os.replace(tmp, ARGS.notes)


def has_content(lines):
    return any(x.strip() not in ("", "-") for x in lines)


# ---------- images ----------

def build_index():
    originals = {}
    for p in sorted(ARGS.photo_dir.rglob("*")):
        if p.suffix.lower() in PHOTO_TYPES:
            originals.setdefault(p.stem, p)
    items = []
    for p in sorted(ARGS.lucid_dir.glob("*.png")):
        items.append({"name": p.name, "lucid": p, "original": originals.get(p.stem)})
    return items


def original_jpeg(path, max_side):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    full = img.size
    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue(), full


# ---------- page ----------

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Sign notes</title>
<style>
:root{--bg:#f6f6f4;--panel:#fff;--ink:#1d1d1b;--muted:#6b6b66;--line:#dcdcd6;--accent:#2457c5;--ok:#1d7a3a;--err:#b3261e}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
.wrap{display:grid;grid-template-columns:230px 1fr;height:100vh}
aside{border-right:1px solid var(--line);overflow:auto;background:var(--panel)}
aside div{padding:5px 10px;cursor:pointer;border-bottom:1px solid #eee;font-size:13px;white-space:nowrap}
aside div.cur{background:#e5ecfb;font-weight:600}aside div.done::before{content:"\2713  ";color:var(--ok)}
main{padding:12px 16px;overflow:auto;display:flex;flex-direction:column;gap:10px}
.top{display:flex;gap:10px;align-items:center}.top h1{font-size:16px;margin:0;flex:1}
.pics{display:grid;grid-template-columns:1fr 1fr;gap:10px}
figure{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px;display:flex;flex-direction:column;min-width:0}
figcaption{color:var(--muted);font-size:12px;margin-bottom:4px}
.frame{position:relative;align-self:center;max-width:100%}.frame img{display:block;max-width:100%;max-height:62vh}
.crop{position:absolute;border:2px dashed #ffd400;pointer-events:none;box-shadow:0 0 0 9999px #0006}
textarea{width:100%;min-height:120px;font:14px/1.5 ui-monospace,Consolas,monospace;padding:8px;border:1px solid var(--line);border-radius:6px}
button,select{font:inherit;padding:5px 12px;border:1px solid var(--line);border-radius:6px;background:var(--panel);cursor:pointer}
button#save{background:var(--accent);color:#fff;border-color:var(--accent)}
.muted{color:var(--muted)}#status.ok{color:var(--ok)}#status.err{color:var(--err)}
kbd{border:1px solid var(--line);border-bottom-width:2px;border-radius:3px;padding:0 4px;font-size:11px}
</style></head><body><div class="wrap">
<aside id="list"></aside>
<main>
  <div class="top"><h1 id="title"></h1><select id="jump"></select>
    <button id="prev">&larr; Prev</button><button id="next">Next &rarr;</button></div>
  <div class="pics">
    <figure><figcaption>Original photo</figcaption>
      <div class="frame"><img id="orig"><div class="crop" id="crop"></div></div>
      <label style="margin-top:6px"><input type="checkbox" id="showcrop" checked> show the square region LUCID processed</label></figure>
    <figure><figcaption>LUCID output (deflared)</figcaption><div class="frame"><img id="lucid"></div></figure>
  </div>
  <div class="muted">What does each sign really say? One line per sign; start a line with spaces to continue the one above.</div>
  <textarea id="txt" spellcheck="true"></textarea>
  <div class="top">
      <button id="save">Save</button>
      <span id="status" class="muted"></span><span style="flex:1"></span>
      <span class="muted" style="font-size:12px"><kbd>Ctrl</kbd>+<kbd>Enter</kbd> save &amp; next · <kbd>Alt</kbd>+<kbd>&larr;</kbd>/<kbd>&rarr;</kbd> prev/next</span>
  </div>
</main></div>
<script>
const $=id=>document.getElementById(id),enc=encodeURIComponent,txt=$("txt");
let items=[],i=0,saved="";
async function api(url,opts){const r=await fetch(url,opts);if(!r.ok)throw new Error(await r.text());return r}
function status(msg,cls){const s=$("status");s.textContent=msg;s.className=cls||"muted"}
function renderList(){
  $("list").innerHTML=items.map((it,k)=>`<div data-k="${k}" class="${k===i?"cur":""} ${it.has_notes?"done":""}">${it.name}</div>`).join("");
  $("list").querySelectorAll("div").forEach(d=>d.onclick=async()=>{const k=+d.dataset.k;if(await save())load(k)});
  const cur=$("list").querySelector(".cur");if(cur)cur.scrollIntoView({block:"nearest"});
  $("jump").innerHTML=items.map((it,k)=>`<option value="${k}" ${k===i?"selected":""}>${k+1}/${items.length}</option>`).join("");
}
function placeCrop(){
  const img=$("orig"),c=$("crop"),it=items[i];
  if(!it||!it.size||!img.naturalWidth||!$("showcrop").checked){c.style.display="none";return}
  const [w,h]=it.size,s=Math.min(w,h),k=img.clientWidth/w;   // LUCID: short side to 512, centre square
  c.style.display="block";c.style.left=((w-s)/2*k)+"px";c.style.top=((h-s)/2*k)+"px";
  c.style.width=(s*k)+"px";c.style.height=(s*k)+"px";
}
async function load(k){
  i=Math.max(0,Math.min(items.length-1,k));const it=items[i];
  $("title").textContent=it.name+(it.original?"":"  (no original photo found)");
  $("orig").src=it.original?`/img/original/${enc(it.name)}`:"";$("lucid").src=`/img/lucid/${enc(it.name)}`;
  const r=await api(`/api/notes/${enc(it.name)}`);saved=await r.text();txt.value=saved;
  renderList();status(it.has_notes?"saved notes loaded":"no notes yet");txt.focus();
}
async function save(){
  const it=items[i];if(txt.value===saved)return true;
  try{const r=await api(`/api/notes/${enc(it.name)}`,{method:"POST",body:txt.value});
    const j=await r.json();saved=txt.value;it.has_notes=j.has_notes;renderList();status("saved to sign_notes.txt","ok");return true}
  catch(e){status("save failed: "+e.message,"err");return false}
}
$("save").onclick=save;
$("next").onclick=async()=>{if(await save()&&i<items.length-1)load(i+1)};
$("prev").onclick=async()=>{if(await save())load(i-1)};
$("jump").onchange=async e=>{const k=+e.target.value;if(await save())load(k)};
$("orig").onload=placeCrop;$("showcrop").onchange=placeCrop;window.onresize=placeCrop;
document.addEventListener("keydown",e=>{
  if((e.ctrlKey||e.metaKey)&&e.key==="Enter"){e.preventDefault();$("next").onclick()}
  else if(e.altKey&&e.key==="ArrowRight"){e.preventDefault();$("next").onclick()}
  else if(e.altKey&&e.key==="ArrowLeft"){e.preventDefault();$("prev").onclick()}
  else if((e.ctrlKey||e.metaKey)&&e.key==="s"){e.preventDefault();save()}
});
window.addEventListener("beforeunload",e=>{if(txt.value!==saved){e.preventDefault();e.returnValue=""}});
(async()=>{
  items=await (await api("/api/list")).json();
  if(!items.length){status("no LUCID outputs found","err");return}
  const first=items.findIndex(it=>!it.has_notes);load(first<0?0:first);
})();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    sizes = {}  # original photo sizes, filled as photos are served

    def log_message(self, fmt, *args):  # quiet
        pass

    def send(self, code, body, ctype="text/plain; charset=utf-8", cache=False):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.end_headers()
        self.wfile.write(data)

    def name_from(self, prefix):
        name = urllib.parse.unquote(self.path[len(prefix):].split("?")[0])
        return next((it for it in INDEX if it["name"] == name), None)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self.send(200, PAGE, "text/html; charset=utf-8")
        if self.path == "/api/list":
            with LOCK:
                notes, _ = read_notes()
            out = []
            for it in INDEX:
                if it["original"] is not None and it["name"] not in self.sizes:
                    with Image.open(it["original"]) as im:
                        self.sizes[it["name"]] = ImageOps.exif_transpose(im).size
                out.append({"name": it["name"], "original": it["original"] is not None,
                            "size": self.sizes.get(it["name"]), "has_notes": has_content(notes.get(it["name"], []))})
            return self.send(200, json.dumps(out), "application/json")
        if self.path.startswith("/api/notes/"):
            it = self.name_from("/api/notes/")
            if it is None:
                return self.send(404, "unknown image")
            with LOCK:
                notes, _ = read_notes()
            return self.send(200, body_to_text(notes.get(it["name"], [])))
        if self.path.startswith("/img/lucid/"):
            it = self.name_from("/img/lucid/")
            if it is None:
                return self.send(404, "unknown image")
            return self.send(200, it["lucid"].read_bytes(), "image/png", cache=True)
        if self.path.startswith("/img/original/"):
            it = self.name_from("/img/original/")
            if it is None or it["original"] is None:
                return self.send(404, "no original photo")
            data, size = original_jpeg(it["original"], ARGS.max_side)
            self.sizes[it["name"]] = size
            return self.send(200, data, "image/jpeg", cache=True)
        return self.send(404, "not found")

    def do_POST(self):
        if not self.path.startswith("/api/notes/"):
            return self.send(404, "not found")
        it = self.name_from("/api/notes/")
        if it is None:
            return self.send(404, "unknown image")
        text = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8")
        with LOCK:
            notes, order = read_notes()
            for other in INDEX:  # every image gets an entry, in file-name order
                if other["name"] not in order:
                    order.append(other["name"])
            notes[it["name"]] = text_to_body(text)
            write_notes(order, notes)
            ok = has_content(notes[it["name"]])
        self.send(200, json.dumps({"has_notes": ok}), "application/json")


def main():
    global ARGS, INDEX
    parser = argparse.ArgumentParser()
    parser.add_argument("--lucid_dir", type=Path, required=True, help="Plain LUCID outputs, <key>.png")
    parser.add_argument("--photo_dir", type=Path, required=True, help="Original photos (searched recursively)")
    parser.add_argument("--notes", type=Path, help="Notes file (default <lucid_dir>/sign_notes.txt)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max_side", type=int, default=1600, help="Original photos are shown at most this big")
    ARGS = parser.parse_args()
    ARGS.notes = ARGS.notes or ARGS.lucid_dir / "sign_notes.txt"
    INDEX = build_index()
    missing = [it["name"] for it in INDEX if it["original"] is None]
    print(f"{len(INDEX)} LUCID outputs, {len(INDEX) - len(missing)} with an original photo; notes -> {ARGS.notes}")
    if missing:
        print("no original photo for:", ", ".join(missing))
    server = ThreadingHTTPServer(("127.0.0.1", ARGS.port), Handler)
    print(f"open http://127.0.0.1:{ARGS.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
