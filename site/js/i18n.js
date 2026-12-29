const I18n = (() => {
  const SUPPORTED = ["es", "en", "pt"];
  const STORAGE_KEY = "f1-telemetry-lab-lang";
  const LOCALES = { es: "es-ES", en: "en-US", pt: "pt-BR" };

  let lang = "es";
  let dict = {};
  const listeners = [];

  function lookup(source, path) {
    return path.split(".").reduce((acc, key) => (acc && acc[key] != null ? acc[key] : null), source);
  }

  function interpolate(template, vars = {}) {
    return String(template).replace(/\{(\w+)\}/g, (_, key) => (vars[key] != null ? vars[key] : `{${key}}`));
  }

  function detectLanguage() {
    try {
      const stored = localStorage.getItem(STORAGE_KEY);
      if (SUPPORTED.includes(stored)) return stored;
    } catch (_) {
      /* localStorage may be blocked */
    }
    const candidates = [...(navigator.languages || []), navigator.language].filter(Boolean);
    for (const raw of candidates) {
      const code = String(raw).toLowerCase().slice(0, 2);
      if (SUPPORTED.includes(code)) return code;
    }
    return "es";
  }

  async function loadDictionary(code) {
    const base = document.documentElement.dataset.i18nBase || "i18n";
    const res = await fetch(`${base}/${code}.json`);
    if (!res.ok) throw new Error(`i18n ${code} (${res.status})`);
    return res.json();
  }

  function t(path, vars) {
    const value = lookup(dict, path);
    if (value == null) return path;
    return interpolate(value, vars);
  }

  function applyDom(root = document) {
    root.querySelectorAll("[data-i18n]").forEach((el) => {
      el.textContent = t(el.dataset.i18n);
    });
    root.querySelectorAll("[data-i18n-html]").forEach((el) => {
      el.innerHTML = t(el.dataset.i18nHtml);
    });
    root.querySelectorAll("[data-i18n-attr]").forEach((el) => {
      el.dataset.i18nAttr.split(";").forEach((pair) => {
        const [attr, key] = pair.split(":").map((part) => part.trim());
        if (attr && key) el.setAttribute(attr, t(key));
      });
    });
    document.documentElement.lang = lang;
    const titleKey = document.documentElement.dataset.i18nTitle;
    if (titleKey) document.title = t(titleKey);
    document.querySelectorAll("[data-lang]").forEach((btn) => {
      const active = btn.dataset.lang === lang;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
  }

  async function setLanguage(code, { persist = true } = {}) {
    const next = SUPPORTED.includes(code) ? code : "es";
    dict = await loadDictionary(next);
    lang = next;
    if (persist) {
      try { localStorage.setItem(STORAGE_KEY, lang); } catch (_) { /* ignore */ }
    }
    applyDom();
    listeners.forEach((fn) => fn(lang));
    return lang;
  }

  function onChange(fn) {
    listeners.push(fn);
  }

  function locale() {
    return LOCALES[lang] || LOCALES.es;
  }

  async function init() {
    const initial = detectLanguage();
    try {
      await setLanguage(initial, { persist: false });
    } catch (error) {
      if (initial !== "es") await setLanguage("es", { persist: false });
      else throw error;
    }
    document.querySelectorAll("[data-lang]").forEach((btn) => {
      btn.addEventListener("click", () => setLanguage(btn.dataset.lang));
    });
    return lang;
  }

  return { init, t, setLanguage, onChange, applyDom, locale, get lang() { return lang; }, SUPPORTED };
})();
