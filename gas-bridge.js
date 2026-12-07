/*
 * gas-bridge.js — google.script.run'ın Apps Script dışında da çalışmasını sağlar.
 * Index.html GitHub Pages'te barındırılınca mevcut çağrılar
 *   google.script.run.withSuccessHandler(f).withFailureHandler(g).startSession(p)
 * aynen kalır; istekler Code.gs içindeki doPost'a gider.
 * GAS_URL: Apps Script "Dağıt > Yeni dağıtım > Web uygulaması" adresi (/exec ile biter).
 */
(function (global) {
  'use strict';
  const GAS_URL = 'https://script.google.com/macros/s/AKfycbz0x17FRR1t9jwAy3eAAix0LMUy8dnqqtHMXqn2m1SMY6ld89wB25Ch71cml_uv3kR5ag/exec';

  function call(fn, args) {
    // text/plain: tarayıcı CORS ön isteği (preflight) göndermez, Apps Script bunu kabul eder
    return fetch(GAS_URL, {
      method: 'POST',
      redirect: 'follow',
      headers: { 'Content-Type': 'text/plain;charset=utf-8' },
      body: JSON.stringify({ fn, args })
    })
      .then(r => { if (!r.ok) throw new Error('Sunucuya ulaşılamadı (' + r.status + ')'); return r.json(); })
      .then(j => { if (!j.ok) throw new Error(j.error); return j.result; });
  }

  function runner(onOk, onErr) {
    return new Proxy({}, {
      get(_, name) {
        if (name === 'withSuccessHandler') return h => runner(h, onErr);
        if (name === 'withFailureHandler') return h => runner(onOk, h);
        if (name === 'withUserObject') return () => runner(onOk, onErr);
        return (...args) => {
          call(name, args)
            .then(res => onOk && onOk(res))
            .catch(err => (onErr ? onErr(err) : console.error(err)));
        };
      }
    });
  }

  if (!(global.google && global.google.script && global.google.script.run)) {
    global.google = global.google || {};
    global.google.script = { run: runner(null, null) };
  }
  global.gasCall = call; // isteyen await ile de kullanabilir: await gasCall('getConfig', [])
})(window);
