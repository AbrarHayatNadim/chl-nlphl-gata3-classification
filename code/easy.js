/* Language choice (remembered on this device) and topic search. */
(function () {
  "use strict";
  var KEY = "easy-lang", buttons = document.querySelectorAll("[data-lang]");
  function show(lang) {
    document.body.dataset.lang = lang;
    buttons.forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.lang === lang)); });
  }
  var saved = null;
  try { saved = localStorage.getItem(KEY); } catch (e) {}
  if (saved === "en" || saved === "bn") {
    show(saved);
    // hiding a language moves everything, so go back to the topic in the address
    var target = location.hash && document.getElementById(location.hash.slice(1));
    if (target) target.scrollIntoView();
  }
  buttons.forEach(function (b) {
    b.addEventListener("click", function () {
      show(b.dataset.lang);
      try { localStorage.setItem(KEY, b.dataset.lang); } catch (e) {}
    });
  });
  if (window.matchMedia("(max-width: 760px)").matches) {
    document.querySelectorAll(".toc").forEach(function (d) { d.open = false; });
  }
  var q = document.getElementById("q");
  if (q) q.addEventListener("input", function () {
    var text = q.value.trim().toLowerCase(), any = false;
    document.querySelectorAll(".chapter").forEach(function (c) {
      var hits = 0;
      c.querySelectorAll("li").forEach(function (li) {
        var ok = li.dataset.q.indexOf(text) !== -1;
        li.hidden = !ok;
        if (ok) hits++;
      });
      c.hidden = !hits;
      any = any || hits > 0;
    });
    document.getElementById("none").hidden = any;
  });
})();
