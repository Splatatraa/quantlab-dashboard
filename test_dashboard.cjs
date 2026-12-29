const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const { JSDOM } = require("jsdom");

const dir = __dirname;
const html = fs.readFileSync(path.join(dir, "index.html"), "utf8");
const appJs = fs.readFileSync(path.join(dir, "app.js"), "utf8");
const dataRaw = fs.readFileSync(path.join(dir, "data/live_dashboard.json"), "utf8");
const dataObj = JSON.parse(dataRaw);

// Privacy check
for (const bad of ["C:\\Users", "Bot trading", "GH_TOKEN", "TELEGRAM_BOT_TOKEN"]) {
  assert(!dataRaw.toLowerCase().includes(bad.toLowerCase()), `Forbidden token found: ${bad}`);
}

const dom = new JSDOM(html, {
  runScripts: "outside-only",
  url: "https://splatatraa.github.io/quantlab-dashboard/",
});
const w = dom.window;
const d = w.document;
const $ = (s) => d.querySelector(s);

w.fetch = async (url) => {
  assert.equal(url, "data/live_dashboard.json");
  return { ok: true, status: 200, json: async () => dataObj };
};

vm.runInContext(appJs, dom.getInternalVMContext(), { filename: "app.js" });

setTimeout(() => {
  try {
    const tabs = Array.from(d.querySelectorAll(".tab"));
    assert.equal(tabs.length, 5);

    for (const btn of tabs) {
      btn.click();
      const txt = $("#app").textContent;
      assert(txt.length > 100, `Empty view on tab ${btn.dataset.tab}`);
      assert(!/undefined|NaN|Infinity/.test(txt), `Bad value rendered on tab ${btn.dataset.tab}`);
    }

    // Check interactive switches on All-Weather
    d.querySelector('.tab[data-tab="allweather"]').click();
    assert(d.querySelectorAll(".chart-svg polyline").length === 4);
    $("#awCapSel").value = "1000";
    $("#awCapSel").dispatchEvent(new w.Event("change", { bubbles: true }));
    assert($("#app").textContent.includes("1 000 €") || $("#app").textContent.includes("1000 €"));

    // Check Crypto tab SVG + trades
    d.querySelector('.tab[data-tab="crypto"]').click();
    assert(d.querySelectorAll(".chart-svg polyline").length === 4);
    assert($("#app").textContent.includes("DONCHIAN_DAILY"));

    // Check Trades tab filter
    d.querySelector('.tab[data-tab="trades"]').click();
    const allRows = d.querySelectorAll("tbody tr").length;
    assert(allRows >= 10, `Expected >= 10 trades, got ${allRows}`);
    $("#trSearch").value = "LTC";
    $("#trSearch").dispatchEvent(new w.Event("input", { bubbles: true }));
    const ltcRows = d.querySelectorAll("tbody tr").length;
    assert(ltcRows >= 1 && ltcRows < allRows, `Search filter failed: ${ltcRows}/${allRows}`);

    // Theme toggle
    $("#themeToggle").click();
    assert(d.body.classList.contains("light"));

    console.log(`OK · Web Dashboard verified: 5 tabs, SVG charts, filters (${allRows} trades -> ${ltcRows} LTC), light/dark toggle, zero PII.`);
    dom.window.close();
  } catch (err) {
    console.error(err);
    process.exit(1);
  }
}, 50);
