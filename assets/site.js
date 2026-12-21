/* VaultRAG page — motion, cursor, navigation */
(function () {
  'use strict';

  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var fine = window.matchMedia('(hover: hover) and (pointer: fine)').matches;

  /* ---------------------------------------------------------- cursor */
  function initCursor() {
    if (!fine || reduced) return;
    var ring = document.getElementById('cur');
    var dot = document.getElementById('curdot');
    var lbl = document.getElementById('curlbl');
    if (!ring || !dot) return;
    document.body.classList.add('has-cur');

    var tx = window.innerWidth / 2, ty = window.innerHeight / 2;
    var rx = tx, ry = ty, dx = tx, dy = ty;

    window.addEventListener('mousemove', function (e) {
      tx = e.clientX; ty = e.clientY;
      dot.style.transform = 'translate(' + tx + 'px,' + ty + 'px)';
    }, { passive: true });

    (function loop() {
      rx += (tx - rx) * 0.16;
      ry += (ty - ry) * 0.16;
      ring.style.transform = 'translate(' + rx + 'px,' + ry + 'px)';
      requestAnimationFrame(loop);
    })();

    document.addEventListener('mouseover', function (e) {
      var t = e.target.closest('[data-cur], a, button, .interactive');
      if (!t) { ring.classList.remove('grow', 'small'); lbl.textContent = ''; return; }
      var mode = t.getAttribute('data-cur') || 'small';
      if (mode === 'grow') {
        ring.classList.add('grow'); ring.classList.remove('small');
        lbl.textContent = t.getAttribute('data-cur-label') || '';
      } else {
        ring.classList.add('small'); ring.classList.remove('grow');
        lbl.textContent = '';
      }
    });
    document.addEventListener('mouseleave', function () {
      document.body.classList.remove('has-cur');
    });
    document.addEventListener('mouseenter', function () {
      document.body.classList.add('has-cur');
    });
  }

  /* ---------------------------------------------------------- nav + rail */
  function initNav() {
    var nav = document.getElementById('nav');
    var prog = document.getElementById('progbar');
    var onScroll = function () {
      if (window.scrollY > 12) nav.classList.add('solid');
      else nav.classList.remove('solid');
      if (prog) {
        var max = document.documentElement.scrollHeight - window.innerHeight;
        prog.style.width = (max > 0 ? (window.scrollY / max) * 100 : 0) + '%';
      }
    };
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });

    var btn = document.getElementById('menubtn');
    var menu = document.getElementById('menu');
    if (btn && menu) {
      var open = function () {
        menu.classList.add('open');
        btn.classList.add('x');
        btn.setAttribute('aria-expanded', 'true');
        document.body.classList.add('locked');
        var links = menu.querySelectorAll('.mlinks a');
        for (var i = 0; i < links.length; i++) {
          links[i].style.animationDelay = (0.08 + i * 0.055) + 's';
        }
      };
      var close = function () {
        menu.classList.remove('open');
        btn.classList.remove('x');
        btn.setAttribute('aria-expanded', 'false');
        document.body.classList.remove('locked');
      };
      btn.addEventListener('click', function () {
        menu.classList.contains('open') ? close() : open();
      });
      menu.querySelectorAll('a').forEach(function (a) { a.addEventListener('click', close); });
      document.addEventListener('keydown', function (e) { if (e.key === 'Escape') close(); });
    }

    /* active section in nav + rail */
    var ids = ['top', 'claim', 'system', 'method', 'results', 'breaking', 'limits'];
    var secs = ids.map(function (id) { return document.getElementById(id); }).filter(Boolean);
    var navLinks = Array.prototype.slice.call(document.querySelectorAll('.navlinks a'));
    var dots = Array.prototype.slice.call(document.querySelectorAll('.rail .dot'));
    if (!('IntersectionObserver' in window)) return;

    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (!en.isIntersecting) return;
        var id = en.target.id;
        navLinks.forEach(function (a) {
          a.classList.toggle('on', a.getAttribute('href') === '#' + id);
        });
        dots.forEach(function (d) {
          d.classList.toggle('on', d.getAttribute('data-sec') === id);
        });
      });
    }, { rootMargin: '-45% 0px -50% 0px', threshold: 0 });
    secs.forEach(function (s) { io.observe(s); });
  }

  /* ---------------------------------------------------------- reveal */
  function initReveal() {
    var els = document.querySelectorAll('.rv');
    if (reduced || !('IntersectionObserver' in window)) {
      els.forEach(function (e) { e.classList.add('in'); });
      return;
    }
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (en.isIntersecting) {
          en.target.classList.add('in');
          io.unobserve(en.target);
        }
      });
    }, { rootMargin: '0px 0px -8% 0px', threshold: 0.06 });
    els.forEach(function (e) { io.observe(e); });
  }

  /* ---------------------------------------------------------- counters */
  function countUp(el, dur) {
    var target = parseFloat(el.getAttribute('data-count'));
    var dec = parseInt(el.getAttribute('data-dec') || '0', 10);
    var suffix = el.getAttribute('data-suffix') || '';
    var comma = el.getAttribute('data-comma') === '1';
    if (isNaN(target)) return;
    function fmt(v) {
      var str = v.toFixed(dec);
      if (comma) str = str.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
      return str + suffix;
    }
    var t0 = null;
    function step(t) {
      if (!t0) t0 = t;
      var p = Math.min((t - t0) / dur, 1);
      var e = 1 - Math.pow(1 - p, 3);
      el.textContent = fmt(target * e);
      if (p < 1) requestAnimationFrame(step);
      else el.textContent = fmt(target);
    }
    requestAnimationFrame(step);
  }
  function initCounters() {
    var els = document.querySelectorAll('[data-count]');
    if (reduced || !('IntersectionObserver' in window)) {
      els.forEach(function (el) {
        var d = parseInt(el.getAttribute('data-dec') || '0', 10);
        var v = parseFloat(el.getAttribute('data-count')).toFixed(d);
        if (el.getAttribute('data-comma') === '1') v = v.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
        el.textContent = v + (el.getAttribute('data-suffix') || '');
      });
      return;
    }
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (!en.isIntersecting) return;
        io.unobserve(en.target);
        countUp(en.target, 1500);
      });
    }, { threshold: 0.4 });
    els.forEach(function (el) { io.observe(el); });
  }

  /* ---------------------------------------------------------- hero timeline */
  function initHero() {
    var lines = document.querySelectorAll('[data-hero-line]');
    var fades = document.querySelectorAll('[data-hero-fade]');
    var hasGsap = typeof window.gsap !== 'undefined';

    if (reduced || !hasGsap) {
      lines.forEach(function (l) { l.style.transform = 'none'; });
      return;
    }
    gsap.registerPlugin(ScrollTrigger);

    var tl = gsap.timeline({ defaults: { ease: 'expo.out' } });
    tl.to(lines, { y: 0, duration: 1.3, stagger: 0.07 }, 0.12)
      .from('.eyebrow', { opacity: 0, y: 10, duration: 0.9 }, 0.42)
      .from(fades, { y: 24, opacity: 0, duration: 1.15, stagger: 0.085 }, 0.55);

    if (!reduced) {
      gsap.to('.hero .wrap', {
        y: -60, opacity: 0.12, ease: 'none',
        scrollTrigger: { trigger: '.hero', start: 'top top', end: 'bottom top', scrub: true }
      });
    }
  }

  /* ---------------------------------------------------------- word reveal */
  function initWordReveal() {
    if (reduced) return;
    var heads = document.querySelectorAll('.sec-head h2');
    heads.forEach(function (h) {
      if (h.dataset.split) return;
      var words = h.textContent.trim().split(/\s+/);
      h.innerHTML = words.map(function (w) {
        return '<span class="w"><i>' + w + '</i></span>';
      }).join(' ');
      h.dataset.split = '1';
      h.classList.add('split');
    });
    if (!('IntersectionObserver' in window)) {
      heads.forEach(function (h) { h.classList.add('in'); });
      return;
    }
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (!en.isIntersecting) return;
        io.unobserve(en.target);
        var ws = en.target.querySelectorAll('.w > i');
        ws.forEach(function (w, i) { w.style.transitionDelay = (i * 0.035) + 's'; });
        en.target.classList.add('in');
      });
    }, { rootMargin: '0px 0px -10% 0px', threshold: 0.15 });
    heads.forEach(function (h) { io.observe(h); });
  }

  /* ---------------------------------------------------------- boot */
  function boot() {
    initCursor();
    initNav();
    initReveal();
    initWordReveal();
    initCounters();
    initHero();
    if (typeof window.initCharts === 'function') window.initCharts();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();

/* ---------------------------------------------------------- charts + scrubber */
window.initCharts = function () {
  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* draw the alignment polylines when they enter view */
  var polys = document.querySelectorAll('polyline.draw');
  polys.forEach(function (pl) {
    var len = 0;
    try { len = pl.getTotalLength(); } catch (e) { len = 0; }
    if (!len) return;
    pl.style.strokeDasharray = len;
    pl.style.strokeDashoffset = reduced ? 0 : len;
  });
  if (!reduced && 'IntersectionObserver' in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (!en.isIntersecting) return;
        io.unobserve(en.target);
        if (typeof window.gsap !== 'undefined') {
          gsap.to(en.target, { strokeDashoffset: 0, duration: 1.6, ease: 'power2.out' });
        } else {
          en.target.style.transition = 'stroke-dashoffset 1.6s ease';
          en.target.style.strokeDashoffset = 0;
        }
      });
    }, { threshold: 0.35 });
    polys.forEach(function (p) { io.observe(p); });
  }

  /* the breaking-point scrubber */
  var input = document.getElementById('pairs');
  if (!input) return;
  var pairsVal = document.getElementById('pairsval');
  var cosVal = document.getElementById('cosval');
  var f1Val = document.getElementById('f1val');
  var verdict = document.getElementById('verdict');

  var VERDICT = [
    'the free attack, removed',
    'the direction, not the text',
    'the direction, not the text',
    'a partial reconstruction',
    'a third of the plain baseline',
    'three quarters of the plain baseline',
    'the unprotected baseline'
  ];

  var charts = [];
  document.querySelectorAll('script.align-data').forEach(function (s) {
    var svg = s.closest('svg');
    if (!svg) return;
    try {
      charts.push({
        d: JSON.parse(s.textContent),
        marker: svg.querySelector('.align-marker'),
        cos: svg.querySelector('.align-cos-dot'),
        f1: svg.querySelector('.align-f1-dot')
      });
    } catch (e) {}
  });

  function fmtCos(v) {
    return (v < 0 ? '\u2212' : '') + Math.abs(v).toFixed(2);
  }

  function render(i) {
    if (pairsVal) pairsVal.textContent = i === 0 ? '0' : (charts[0] ? charts[0].d.pairs[i] : i);
    var d0 = charts[0] && charts[0].d;
    if (cosVal && d0) cosVal.textContent = fmtCos(d0.cos[i]);
    if (f1Val && d0) f1Val.textContent = (d0.f1[i] * 100).toFixed(1) + '%';
    if (verdict) verdict.textContent = VERDICT[i] || '';
    charts.forEach(function (c) {
      if (!c.marker) return;
      c.marker.setAttribute('opacity', '1');
      var x = c.d.x[i];
      var line = c.marker.querySelector('line');
      if (line) { line.setAttribute('x1', x); line.setAttribute('x2', x); }
      if (c.cos) { c.cos.setAttribute('cx', x); c.cos.setAttribute('cy', c.d.ya[i]); }
      if (c.f1) { c.f1.setAttribute('cx', x); c.f1.setAttribute('cy', c.d.yb[i]); }
    });
  }

  input.addEventListener('input', function () { render(+input.value); });
  render(+input.value);
};
