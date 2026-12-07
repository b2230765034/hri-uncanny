/*
 * face-tracker.js — HRI Grup 4, uncanny valley deneyi için yüz tepkisi modülü
 *
 * Gizlilik ilkesi: kamera görüntüsü HİÇBİR YERE yüklenmez ve kaydedilmez.
 * Her kare katılımcının tarayıcısında MediaPipe Face Landmarker ile işlenir,
 * yalnızca deneme başına özet sayılar (ör. kaş çatma değişimi) döner.
 *
 * Kullanım (deney kodu içinden):
 *   await FaceTracker.init();                 // kamera izni + model yükleme
 *   FaceTracker.attachPreview(videoKutusu);   // sadece kalibrasyonda göster
 *   const c = await FaceTracker.calibrate();  // 3 sn nötr yüz, kalite kontrolü
 *   FaceTracker.detachPreview();              // deney sırasında kendi yüzünü GÖRMESİN
 *   // her denemede:
 *   FaceTracker.beginTrial(trial_index);      // fixation başladığında (baseline)
 *   FaceTracker.stimOn();                     // yüz görseli ekrana geldiğinde
 *   const face = FaceTracker.stimOff();       // görsel kalktığında -> özet nesne
 *   FaceTracker.stop();                       // deney bitince kamerayı kapat
 */
(function (global) {
  'use strict';

  const MP_VERSION = '1.3.0';
  const MP_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
  const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

  // Deneme başına dönen alanlar (sunucu ve analiz bu listeyi kullanır)
  const FACE_KEYS = [
    'face_frames_base', 'face_frames_stim', 'face_valid_ratio', 'face_fps', 'baseline_source',
    'brow_down_d', 'brow_down_peak', 'brow_inner_up_d',
    'nose_sneer_d', 'nose_sneer_peak',
    'smile_d', 'smile_peak',
    'eye_wide_d', 'eye_squint_d', 'jaw_open_d',
    'blink_count', 'head_dist_change', 'head_yaw_abs', 'head_pitch_d', 'look_away_ratio'
  ];

  // Blendshape adları -> bizim sinyallerimiz (sol/sağ ortalaması)
  const SIGNALS = {
    brow_down: ['browDownLeft', 'browDownRight'],     // kaş çatma ≈ corrugator (olumsuz duygu)
    brow_inner_up: ['browInnerUp'],                   // kaş içi kalkması (endişe/şaşkınlık)
    nose_sneer: ['noseSneerLeft', 'noseSneerRight'],  // burun kırıştırma ≈ iğrenme
    smile: ['mouthSmileLeft', 'mouthSmileRight'],     // gülümseme ≈ zygomaticus (olumlu duygu)
    eye_wide: ['eyeWideLeft', 'eyeWideRight'],        // göz açılması (şaşkınlık)
    eye_squint: ['eyeSquintLeft', 'eyeSquintRight'],
    jaw_open: ['jawOpen'],
    blink: ['eyeBlinkLeft', 'eyeBlinkRight']
  };
  const LOOK_AWAY_DEG = 20;   // baş bu açıdan fazla dönükse "ekrana bakmıyor" sayılır
  const BLINK_THRESHOLD = 0.5;

  let landmarker = null, video = null, stream = null, running = false;
  let phase = null, trial = null, frames = [];
  let calib = null;           // kalibrasyondan nötr ortalamalar (yedek baseline)
  let fpsTimes = [];
  let lastTs = -1, lastVideoTime = -1, holder = null;

  // ---------- yardımcılar ----------
  const mean = a => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : null);
  const max = a => (a.length ? Math.max(...a) : null);
  const r4 = x => (x == null || !isFinite(x) ? null : Math.round(x * 10000) / 10000);

  function readFrame(res, t) {
    const f = { t, ok: false };
    if (!res || !res.faceBlendshapes || !res.faceBlendshapes.length) return f;
    const cats = res.faceBlendshapes[0].categories;
    const by = {};
    for (const c of cats) by[c.categoryName] = c.score;
    for (const [k, names] of Object.entries(SIGNALS)) f[k] = mean(names.map(n => by[n] ?? 0));
    const m = res.facialTransformationMatrixes && res.facialTransformationMatrixes[0] &&
              res.facialTransformationMatrixes[0].data;
    if (m) {
      // 4x4, sütun öncelikli. R = [[m0,m4,m8],[m1,m5,m9],[m2,m6,m10]], öteleme = (m12,m13,m14)
      f.yaw = Math.asin(Math.max(-1, Math.min(1, -m[2]))) * 180 / Math.PI;
      f.pitch = Math.atan2(m[6], m[10]) * 180 / Math.PI;
      f.dist = Math.abs(m[14]);   // kameraya uzaklık (yaklaşık cm)
    }
    f.ok = true;
    return f;
  }

  function loop() {
    if (!running) return;
    const now = performance.now();
    // Aynı kamera karesini iki kez işleme (rAF ekran hızında, kamera ~30 fps)
    if (video.readyState >= 2 && now > lastTs && video.currentTime !== lastVideoTime) {
      lastTs = now; lastVideoTime = video.currentTime;
      let res = null;
      try { res = landmarker.detectForVideo(video, now); } catch (e) { /* tek kare hatası önemsiz */ }
      fpsTimes.push(now);
      if (fpsTimes.length > 60) fpsTimes.shift();
      if (phase) frames.push({ ...readFrame(res, now), phase });
    }
    requestAnimationFrame(loop);
  }

  function currentFps() {
    if (fpsTimes.length < 2) return 0;
    return (fpsTimes.length - 1) * 1000 / (fpsTimes[fpsTimes.length - 1] - fpsTimes[0]);
  }

  function signalMeans(fr) {
    const ok = fr.filter(f => f.ok);
    const out = { n: ok.length };
    for (const k of Object.keys(SIGNALS)) out[k] = mean(ok.map(f => f[k]));
    out.dist = mean(ok.filter(f => f.dist != null).map(f => f.dist));
    out.pitch = mean(ok.filter(f => f.pitch != null).map(f => f.pitch));
    out.yaw = mean(ok.filter(f => f.yaw != null).map(f => f.yaw));
    return out;
  }

  // ---------- genel API ----------
  async function init() {
    if (landmarker) return { ok: true };
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Bu tarayıcı kamera erişimini desteklemiyor.');
    }
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }, audio: false
    });
    video = document.createElement('video');
    video.playsInline = true; video.muted = true; video.autoplay = true;
    video.srcObject = stream;
    video.style.cssText = 'width:100%;height:100%;object-fit:cover;transform:scaleX(-1);border-radius:12px';
    document.body.appendChild(video); detachPreview();
    await video.play();

    const { FilesetResolver, FaceLandmarker } = await import(`${MP_URL}/vision_bundle.mjs`);
    const fileset = await FilesetResolver.forVisionTasks(`${MP_URL}/wasm`);
    const opts = delegate => ({
      baseOptions: { modelAssetPath: MODEL_URL, delegate },
      runningMode: 'VIDEO', numFaces: 1,
      outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true
    });
    try { landmarker = await FaceLandmarker.createFromOptions(fileset, opts('GPU')); }
    catch (e) { landmarker = await FaceLandmarker.createFromOptions(fileset, opts('CPU')); }

    running = true;
    loop();
    return { ok: true };
  }

  function attachPreview(container) { if (video && container) { container.innerHTML = ''; container.appendChild(video); } }
  // Önizlemeyi gizle ama videoyu DOM'da tut: DOM dışındaki video bazı tarayıcılarda kare üretmeyi durdurur
  function detachPreview() {
    if (!video) return;
    if (!holder) {
      holder = document.createElement('div');
      holder.setAttribute('aria-hidden', 'true');
      holder.style.cssText = 'position:fixed;left:0;bottom:0;width:2px;height:2px;opacity:0.01;pointer-events:none;overflow:hidden;z-index:-1';
      document.body.appendChild(holder);
    }
    holder.appendChild(video);
  }

  // Nötr yüz kalibrasyonu: yüz bulunma oranı ve hız kontrolü + yedek baseline
  async function calibrate(ms = 3000) {
    frames = []; phase = 'calib';
    await new Promise(r => setTimeout(r, ms));
    phase = null;
    const all = frames; frames = [];
    const valid = all.filter(f => f.ok).length / Math.max(1, all.length);
    const fps = currentFps();
    calib = signalMeans(all);
    const ok = valid >= 0.9 && fps >= 12;
    let msg = 'Hazır.';
    if (fps < 12) msg = 'Bilgisayar yüz analizi için yavaş kalıyor (' + fps.toFixed(0) + ' kare/sn).';
    else if (valid < 0.9) msg = 'Yüzünüz yeterince görünmüyor. Ekrana dönün, ışığı yüzünüzün önüne alın.';
    return { ok, valid_ratio: r4(valid), fps: Math.round(fps), msg };
  }

  function liveStatus() {
    // kalibrasyon ekranında canlı geri bildirim için
    return { fps: Math.round(currentFps()), running };
  }

  function beginTrial(trialIndex) { trial = trialIndex; frames = []; phase = 'base'; }
  function stimOn() { phase = 'stim'; }

  function stimOff() {
    phase = null;
    const base = frames.filter(f => f.phase === 'base');
    const stim = frames.filter(f => f.phase === 'stim');
    frames = [];
    const b = signalMeans(base);
    const useTrialBase = b.n >= 3;
    const B = useTrialBase ? b : (calib || b);
    // Baş açıları kalibrasyondaki duruşa göre: kamera yanda duruyorsa sabit açı "bakmıyor" sayılmasın
    const ref = calib && calib.n >= 10 ? calib : B;
    const yawRel = f => (f.yaw || 0) - (ref.yaw || 0);
    const pitchRel = f => (f.pitch || 0) - (ref.pitch || 0);
    const stimOk = stim.filter(f => f.ok);
    const series = k => stimOk.map(f => f[k]);
    const d = k => { const m = mean(series(k)); return m == null || B[k] == null ? null : m - B[k]; };
    const pk = k => { const m = max(series(k)); return m == null || B[k] == null ? null : m - B[k]; };

    let blinks = 0, closed = false;
    for (const f of stimOk) {
      if (f.blink > BLINK_THRESHOLD && !closed) { blinks++; closed = true; }
      else if (f.blink <= BLINK_THRESHOLD) closed = false;
    }
    const posed = stimOk.filter(f => f.yaw != null);
    const away = stim.filter(f => !f.ok || Math.abs(yawRel(f)) > LOOK_AWAY_DEG ||
                                   Math.abs(pitchRel(f)) > LOOK_AWAY_DEG).length;
    const sDist = mean(posed.map(f => f.dist));
    const sPitch = mean(posed.map(f => f.pitch));

    const out = {
      face_frames_base: base.length,
      face_frames_stim: stim.length,
      face_valid_ratio: r4(stimOk.length / Math.max(1, stim.length)),
      face_fps: Math.round(currentFps()),
      baseline_source: useTrialBase ? 'trial' : 'calibration',
      brow_down_d: r4(d('brow_down')), brow_down_peak: r4(pk('brow_down')),
      brow_inner_up_d: r4(d('brow_inner_up')),
      nose_sneer_d: r4(d('nose_sneer')), nose_sneer_peak: r4(pk('nose_sneer')),
      smile_d: r4(d('smile')), smile_peak: r4(pk('smile')),
      eye_wide_d: r4(d('eye_wide')), eye_squint_d: r4(d('eye_squint')), jaw_open_d: r4(d('jaw_open')),
      blink_count: blinks,
      head_dist_change: r4(sDist != null && B.dist ? sDist / B.dist - 1 : null), // + = geri çekilme
      head_yaw_abs: r4(mean(posed.map(f => Math.abs(yawRel(f))))), // kalibrasyona göre |sapma|
      head_pitch_d: r4(sPitch != null && B.pitch != null ? sPitch - B.pitch : null),
      look_away_ratio: r4(away / Math.max(1, stim.length))
    };
    trial = null;
    return out;
  }

  function stop() {
    running = false; phase = null;
    if (stream) stream.getTracks().forEach(t => t.stop());
    if (landmarker) { try { landmarker.close(); } catch (e) {} }
    if (video && video.parentNode) video.parentNode.removeChild(video);
    landmarker = null; stream = null; video = null;
  }

  global.FaceTracker = { init, attachPreview, detachPreview, calibrate, liveStatus,
                         beginTrial, stimOn, stimOff, stop, FACE_KEYS, version: 'face-1.0' };
})(window);
