"use strict";

const scenes = [
  { id: "atrium", name: "Golden hour", frames: 121, lang: "en", cues: [
    [0, "Look at the light on the wall."], [1.68, "That's my favorite part of this room."], [4.24, ""]
  ] },
  { id: "vinyl", name: "Record collection", frames: 157, lang: "en", cues: [
    [0, "I found this old record yesterday."], [2.68, "The second track"],
    [3.76, "sounds even better than I remembered."], [6.4, ""]
  ] },
  { id: "studio", name: "Studio", frames: 85, lang: "en", cues: [
    [0, "Give the idea a day."], [1.59, "The details can wait."]
  ] },
  { id: "lanterns", name: "Lantern light", frames: 193, lang: "zh", cues: [
    [0, "灯笼亮了。"], [1.01, "今晚大家都来，"], [2.88, "我们一边喝茶，"],
    [4.5, "一边听戏，"], [5.87, "慢慢聊到夜深。"], [7.9, ""]
  ] },
  { id: "sunroom", name: "Afternoon sun", frames: 145, lang: "zh", cues: [
    [0, "下午的阳光刚好照进来，"], [2.13, "我把窗户打开了，"],
    [3.75, "屋里一下子舒服多了。"], [5.75, ""]
  ] },
  { id: "p11_zh2", name: "Tree shade", frames: 121, lang: "zh", cues: [
    [0, "入口那棵树今年长得特别快，"], [2.66, "已经够给半条街遮阴了。"], [4.8, ""]
  ] },
  { id: "p14_zh1", name: "Gallery arches", frames: 109, lang: "zh", cues: [
    [0, "我刚发现，二楼也有展厅，"], [2.43, "咱们看完这里再上去吧。"], [4.34, ""]
  ] },
  { id: "p17_zh1", name: "Seaside", frames: 109, lang: "zh", cues: [
    [0, "原来那条路修好了，"], [1.91, "我们这次可以直接走到海边。"]
  ] },
  { id: "p23_zh1", name: "Window light", frames: 121, lang: "zh", cues: [
    [0, "我刚在窗边拍到一束特别好看的光，"], [3.08, "照片洗出来给你看。"], [4.9, ""]
  ] },
  { id: "p27_zh2", name: "Fresh tea", frames: 97, lang: "zh", cues: [
    [0, "这杯茶刚泡好，"], [1.35, "再等一会儿，"], [2.24, "味道会更足。"], [3.75, ""]
  ] },
  { id: "p28_zh1", name: "Bag charm", frames: 121, lang: "zh", cues: [
    [0, "我给那个小书包加了一个挂件，"], [2.7, "走路的时候会轻轻响。"], [4.85, ""]
  ] },
  { id: "p29_zh1", name: "Citrus coffee", frames: 121, lang: "zh", cues: [
    [0, "这杯咖啡有一点柑橘味，"], [2.5, "放凉之后反而更明显。"], [4.72, ""]
  ] },
  { id: "p39_zh1", name: "Garden bloom", frames: 133, lang: "zh", cues: [
    [0, "花园角落那朵花终于开了，"], [2.52, "我昨天经过的时候，"],
    [4, "还是个花苞。"], [5.28, ""]
  ] }
];

const get = id => document.getElementById(id);
const player = get("player");
const lead = get("general");
const other = get("refiner");
const videos = [lead, other];
const wipe = get("wipe");
const seek = get("seek");
const weights = get("weights");
const picker = get("picker");
const busy = player.querySelector(".buffer");
const captions = get("subtitles");
const transcript = get("transcript");
const fps = 24;
const wrap = n => (n + scenes.length) % scenes.length;
const modes = [...get("modes").querySelectorAll("button")];

function setTheme() {
  const dark = location.hash !== "#light";
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  get("theme").setAttribute("aria-label", dark ? "Light theme" : "Dark theme");
  document.querySelector('meta[name="theme-color"]').content =
    getComputedStyle(document.documentElement).getPropertyValue("--base").trim();
}
get("theme").onclick = () => {
  location.replace(document.documentElement.dataset.theme === "dark" ? "#light" : "#dark");
};
window.addEventListener("hashchange", setTheme);
setTheme();

let selected = -1;
let wantsPlay = !matchMedia("(prefers-reduced-motion: reduce)").matches && !navigator.connection?.saveData;
let position = 0;
let length = 0;
let generation = 0;
let animation = 0;
let loadingTimer = 0;
let scrubbing = false;
let onScreen = true;

const items = scenes.map((scene, i) => {
  const poster = document.createElement("button");
  const img = new Image();
  img.loading = "lazy";
  img.src = "./media/" + scene.id + "-general.jpg";
  img.alt = scene.name;
  img.draggable = false;
  poster.className = "portrait";
  poster.dataset.title = scene.name;
  poster.tabIndex = -1;
  poster.append(img);
  poster.onclick = () => select(i);
  get("rail").append(poster);

  const choice = document.createElement("button");
  const thumbnail = img.cloneNode();
  thumbnail.alt = "";
  const label = document.createElement("span");
  label.textContent = scene.name;
  choice.append(thumbnail, label);
  choice.onclick = () => {
    select(i);
    picker.close();
  };
  get("steps").append(choice);
  return { poster, choice };
});

function setSplit() {
  player.style.setProperty("--split", wipe.value + "%");
  const left = Math.round(wipe.valueAsNumber);
  const mode = wipe.value === "0" || wipe.value === "100" ? wipe.value : "50";
  if (player.dataset.view !== mode) {
    player.dataset.view = mode;
    modes.forEach(b => b.setAttribute("aria-pressed", b.dataset.split === mode));
  }
  wipe.setAttribute("aria-valuetext", left + "% official, " + (100 - left) + "% efficient");
}
modes.forEach(button => {
  button.onclick = () => {
    wipe.value = button.dataset.split;
    setSplit();
  };
});
wipe.oninput = setSplit;
setSplit();

function timeLabel(seconds) {
  return "0:" + String(Math.floor(seconds)).padStart(2, "0");
}

function displayTime(seconds) {
  position = Math.min(seconds, length);
  const cue = scenes[selected].cues.findLast(([start]) => position >= start);
  if (transcript.textContent !== cue[1]) transcript.textContent = cue[1];
  seek.value = position;
  seek.style.setProperty("--played", (100 * position / length) + "%");
  const value = timeLabel(position);
  if (get("elapsed").textContent !== value) {
    get("elapsed").textContent = value;
    seek.setAttribute("aria-valuetext", value + " of " + timeLabel(length));
  }
}

function align() {
  for (const v of videos) {
    if (v.readyState && Math.abs(v.currentTime - position) > .008) v.currentTime = position;
  }
}

function showBuffer(wait) {
  if (!wait) {
    clearTimeout(loadingTimer);
    loadingTimer = 0;
    busy.hidden = true;
  } else if (!loadingTimer) {
    loadingTimer = setTimeout(() => { busy.hidden = false; }, 450);
  }
}

function stop() {
  generation++;
  cancelAnimationFrame(animation);
  videos.forEach(v => v.pause());
  other.playbackRate = 1;
  showBuffer(false);
}

function fail() {
  wantsPlay = false;
  update();
  get("retry").hidden = false;
}

function playPair() {
  const current = generation;
  Promise.all(videos.map(v => v.play())).catch(error => {
    if (current !== generation || error.name === "AbortError") return;
    if (error.name === "NotAllowedError") {
      wantsPlay = false;
      update();
    } else {
      fail();
    }
  });
}

// General is the only audible track and the master clock. Never advance a
// comparison with just one side buffered; restart both at the same timestamp.
function tick() {
  if (lead.ended) {
    stop();
    displayTime(0);
    align();
    playPair();
  } else if (videos.some(v => v.readyState < 3 && !v.ended)) {
    for (const v of videos) {
      if (v.readyState >= 3 && !v.paused) v.pause();
    }
    showBuffer(true);
  } else {
    showBuffer(false);
    if (lead.paused || (other.paused && !other.ended)) playPair();
    displayTime(lead.currentTime);
    // An audio device taking over as master clock can briefly shift playback
    // by a frame. Smooth that difference instead of repeatedly seeking.
    const delta = position - other.currentTime;
    if (Math.abs(delta) > .12 && !other.seeking) {
      other.currentTime = position;
    } else {
      const rate = Math.abs(delta) < .009 ? 1 : delta > 0 ? 1.07 : .93;
      if (other.playbackRate !== rate) other.playbackRate = rate;
    }
  }
  animation = requestAnimationFrame(tick);
}

function update() {
  stop();
  player.classList.toggle("playing", wantsPlay);
  get("play").setAttribute("aria-label", wantsPlay ? "Pause" : "Play");
  if (!wantsPlay || scrubbing || document.hidden || picker.open || !onScreen) return;
  if (position >= length - .02) displayTime(0);
  for (const v of videos) v.preload = "auto";
  align();
  playPair();
  animation = requestAnimationFrame(tick);
}

function select(i, retry = false) {
  if (i === selected && !retry) return;
  stop();
  selected = i;
  const scene = scenes[i];
  length = scene.frames / fps;
  seek.max = length;
  seek.setAttribute("aria-valuetext", "0:00 of " + timeLabel(length));
  get("duration").textContent = timeLabel(length);
  get("retry").hidden = true;
  transcript.lang = scene.lang;
  get("number").textContent = String(i + 1).padStart(2, "0") + " / " + String(scenes.length).padStart(2, "0");
  get("current").textContent = scene.name;
  get("language").textContent = scene.lang === "zh" ? "Mandarin" : "English";
  player.setAttribute("aria-label", scene.name + " comparison");
  displayTime(0);

  const half = Math.floor(scenes.length / 2);
  items.forEach(({poster, choice}, index) => {
    const offset = wrap(index - i + half) - half;
    // The reel has two neighboring portraits on each side, regardless of library size.
    poster.hidden = Math.abs(offset) > 2;
    const jump = Math.abs(+poster.dataset.pos - offset) > 2;
    poster.style.transition = jump ? "none" : "";
    poster.dataset.pos = offset;
    poster.disabled = index === i;
    choice.setAttribute("aria-pressed", index === i);
  });

  for (const v of videos) {
    const path = "./media/" + scene.id + "-" + v.id;
    v.poster = path + ".jpg";
    v.preload = wantsPlay ? "auto" : "none";
    v.src = path + ".mp4";
    v.load();
  }
  update();
}

get("prev").onclick = () => select(wrap(selected - 1));
get("next").onclick = () => select(wrap(selected + 1));
get("browse").onclick = () => {
  stop();
  picker.showModal();
  items[selected].choice.focus();
};
get("close-picker").onclick = () => picker.close();
picker.onclick = event => { if (event.target === picker) picker.close(); };
picker.onclose = update;

let swipeStart;
get("rail").addEventListener("touchstart", e => { swipeStart = e.touches[0]; }, { passive: true });
get("rail").addEventListener("touchend", e => {
  const touch = e.changedTouches[0];
  const dx = touch.clientX - swipeStart.clientX;
  if (Math.abs(dx) > 38 && Math.abs(dx) > Math.abs(touch.clientY - swipeStart.clientY)) {
    select(wrap(selected + (dx < 0 ? 1 : -1)));
  }
});
get("retry").onclick = () => { wantsPlay = true; select(selected, true); };
get("play").onclick = () => {
  wantsPlay = !wantsPlay;
  if (!get("retry").hidden) select(selected, true);
  else update();
  if (!wantsPlay) align();
};

seek.onpointerdown = event => {
  seek.setPointerCapture(event.pointerId);
  scrubbing = true;
  stop();
};
seek.oninput = () => {
  displayTime(seek.valueAsNumber);
  for (const v of videos) v.preload = "auto";
  align();
};
seek.onlostpointercapture = () => { scrubbing = false; update(); };

for (const v of videos) {
  v.onloadedmetadata = align;
  v.onerror = () => { if (v.error) fail(); };
}

get("sound").onclick = () => {
  lead.muted = !lead.muted;
  player.classList.toggle("audible", !lead.muted);
  get("sound").setAttribute("aria-label", lead.muted ? "Unmute" : "Mute");
};
get("captions").onclick = () => {
  captions.hidden = !captions.hidden;
  get("captions").setAttribute("aria-pressed", !captions.hidden);
};

function expanded(value) {
  player.classList.toggle("expanded", value);
  get("expand").setAttribute("aria-label", value ? "Exit fullscreen" : "Fullscreen");
  document.querySelector(".masthead").inert = value;
  document.querySelector(".heading").inert = value;
  get("rail").inert = value;
}
get("expand").onclick = async () => {
  if (document.fullscreenElement) await document.exitFullscreen();
  else if (player.classList.contains("expanded")) expanded(false);
  else if (document.fullscreenEnabled) {
    try { await player.requestFullscreen(); } catch { expanded(true); }
  } else expanded(true);
};
document.addEventListener("fullscreenchange", () => expanded(document.fullscreenElement === player));

document.addEventListener("click", event => {
  if (!weights.contains(event.target)) weights.open = false;
});
document.addEventListener("keydown", event => {
  if (picker.open) return;
  if (event.key === "Escape") {
    if (weights.open) weights.querySelector("summary").focus();
    weights.open = false;
    if (!document.fullscreenElement) expanded(false);
  }
  if (event.target.tagName === "INPUT" || event.altKey || event.metaKey || event.ctrlKey) return;
  if (event.key === "ArrowLeft") get("prev").click();
  if (event.key === "ArrowRight") get("next").click();
  if (event.code === "Space" && event.target === document.body) {
    event.preventDefault();
    get("play").click();
  }
});

document.addEventListener("visibilitychange", update);
new IntersectionObserver(([entry]) => {
  if (onScreen !== entry.isIntersecting) {
    onScreen = entry.isIntersecting;
    update();
  }
}).observe(player);
select(0);
