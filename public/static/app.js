const $ = (id) => document.getElementById(id);

// Ảnh to từ điện thoại được thu nhỏ ngay trên máy trước khi gửi,
// mô hình chỉ cần 256 px nên không mất gì mà gửi nhanh hơn nhiều.
const MAX_SIDE = 1024;
let busy = false;
let previewUrl = null;

/* ---------- Nền sáng, nền tối ---------- */
function showTheme() {
  $("themeBtn").textContent = document.documentElement.dataset.theme === "dark" ? "Nền sáng" : "Nền tối";
}
$("themeBtn").addEventListener("click", () => {
  const root = document.documentElement;
  if (root.dataset.theme === "dark") delete root.dataset.theme;
  else root.dataset.theme = "dark";
  try { localStorage.setItem("theme", root.dataset.theme || "light"); } catch (e) {}
  showTheme();
});
showTheme();

/* ---------- Nhận ảnh: chọn, chụp, kéo thả, dán ---------- */
document.querySelectorAll("[data-pick]").forEach((button) => {
  button.addEventListener("click", () => $(button.dataset.pick).click());
});
for (const id of ["fileInput", "cameraInput"]) {
  $(id).addEventListener("change", (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (file) analyze(file);
  });
}

const tray = $("tray");
for (const type of ["dragenter", "dragover"]) {
  tray.addEventListener(type, (e) => { e.preventDefault(); tray.classList.add("over"); });
}
for (const type of ["dragleave", "drop"]) {
  tray.addEventListener(type, () => tray.classList.remove("over"));
}
tray.addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer.files[0]) analyze(e.dataTransfer.files[0]);
});
document.addEventListener("paste", (e) => {
  const file = [...(e.clipboardData?.files || [])].find((f) => f.type.startsWith("image/"));
  if (file) analyze(file);
});

document.querySelectorAll(".sample").forEach((button) => {
  button.addEventListener("click", async () => {
    try {
      const blob = await (await fetch(button.dataset.src)).blob();
      await analyze(new File([blob], "mau.jpg", { type: "image/jpeg" }), button);
    } catch (e) {
      showError("Không tải được ảnh mẫu. Bạn thử lại nhé.");
    }
  });
});

/* ---------- Gửi ảnh ---------- */
async function shrink(file) {
  if (!window.createImageBitmap) return file;
  try {
    const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
    const scale = MAX_SIDE / Math.max(bitmap.width, bitmap.height);
    if (scale >= 1) return file;
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(bitmap.width * scale);
    canvas.height = Math.round(bitmap.height * scale);
    canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    return await new Promise((done) => canvas.toBlob((b) => done(b || file), "image/jpeg", 0.92));
  } catch (e) {
    return file;
  }
}

async function analyze(file, sample = null) {
  if (busy) return;
  if (!/^image\/(jpeg|png)$/.test(file.type)) {
    showError("File này không phải ảnh JPG hoặc PNG.");
    return;
  }
  busy = true;
  $("error").hidden = true;
  showPhoto(file);
  document.querySelectorAll(".sample").forEach((b) => b.setAttribute("aria-pressed", b === sample));

  try {
    const form = new FormData();
    form.append("file", await shrink(file), "la.jpg");
    const response = await fetch("/predict", { method: "POST", body: form });
    // Vercel chặn ảnh quá nặng trước khi tới Flask, lúc đó không có JSON trả về
    const data = response.status === 413
      ? { error: "Ảnh nặng quá. Bạn thu nhỏ rồi gửi lại nhé." }
      : await response.json();
    if (data.success) showResult(data, sample ? sample.dataset.truth : "");
    else { hideResult(); showError(data.error); }
  } catch (e) {
    hideResult();
    showError("Không gọi được máy chủ. Bạn kiểm tra mạng rồi thử lại nhé.");
  } finally {
    busy = false;
    $("scan").hidden = true;
  }
}

/* ---------- Hiện kết quả ---------- */
function showPhoto(file) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  $("empty").hidden = true;
  $("photo").hidden = false;
  $("again").hidden = false;
  $("imgBefore").src = previewUrl;
  $("scan").hidden = false;
  $("result").setAttribute("aria-busy", "true");
  for (const id of ["imgAfter", "wipeLine", "wipeLabel"]) $(id).hidden = true;
}

function hideResult() {
  $("desk").classList.remove("done");
  $("result").hidden = true;
}

const percent = (x) => (x * 100).toLocaleString("vi-VN", { maximumFractionDigits: 1 }) + "%";

function showResult(data, truth) {
  const p = data.prediction;
  const img = data.images;

  $("imgBefore").src = img.original;
  $("imgAfter").src = img.enhanced;
  for (const id of ["imgAfter", "wipeLine", "wipeLabel", "result"]) $(id).hidden = false;
  $("desk").classList.add("done");
  $("result").removeAttribute("aria-busy");
  $("wipe").value = 50;
  setWipe(50);

  $("result").className = "result" + (p.uncertain || p.no_leaf ? " unsure" : p.healthy ? " healthy" : "");
  $("crop").textContent = p.crop;
  $("name").textContent = p.name;
  $("name").title = p.en;
  $("percent").textContent = percent(p.confidence);
  $("fill").style.width = "0";
  requestAnimationFrame(() => requestAnimationFrame(() => { $("fill").style.width = p.confidence * 100 + "%"; }));

  const notice = p.no_leaf
    ? "Hầu như không thấy lá trong ảnh này, nên kết quả bên dưới không đáng tin."
    : p.uncertain
      ? "Mô hình chưa chắc. Thử chụp gần một chiếc lá, đủ sáng, trên nền trơn."
      : "";
  $("notice").textContent = notice;
  $("notice").hidden = !notice;

  $("truth").textContent = truth ? "Nhãn thật của ảnh mẫu này: " + truth + "." : "";
  $("truth").hidden = !truth;

  $("signs").textContent = p.signs;
  $("actions").replaceChildren(...p.actions.map((text) => element("li", text)));
  $("others").replaceChildren(...data.top_predictions.slice(1, 4).map((o) => {
    const li = document.createElement("li");
    li.append(element("span", o.label), element("span", percent(o.confidence)));
    return li;
  }));

  $("step1").src = img.original;
  $("step2").src = img.mask;
  $("step3").src = img.masked;
  $("step4").src = img.enhanced;

  if (window.matchMedia("(max-width: 860px)").matches) $("result").scrollIntoView({ block: "start" });
}

function element(tag, text) {
  const el = document.createElement(tag);
  el.textContent = text;
  return el;
}

function setWipe(value) {
  // kéo sang phải thì thấy nhiều ảnh đã xử lý hơn
  $("photo").style.setProperty("--cut", 100 - value + "%");
}
$("wipe").addEventListener("input", (e) => setWipe(e.target.value));

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = false;
}
