// Frontend smoke test: starts the production build (`next start`) and checks the pages render.
// Run after `npm run build`:  npm run test:smoke
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { after, before, test } from "node:test";

const PORT = Number(process.env.SMOKE_PORT ?? 3123); // override if 3123 is busy
const BASE = `http://127.0.0.1:${PORT}`;
let server;

async function waitForServer(timeoutMs = 60000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const res = await fetch(BASE);
      if (res.ok) return;
    } catch {
      /* not up yet */
    }
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error("next start did not come up in time");
}

before(async () => {
  server = spawn(process.execPath, ["node_modules/next/dist/bin/next", "start", "-p", String(PORT)], {
    stdio: "ignore",
  });
  await waitForServer();
});

after(() => server?.kill());

test("S1 landing page renders the heart-first pitch, the hero scan and the disclaimer", async () => {
  const html = await (await fetch(BASE)).text();
  assert.match(html, /Measure only/);
  assert.match(html, /Fetal Heart &amp; Health Screening/);
  assert.match(html, /four-chamber view/);
  assert.match(html, /not a medical device/);
  assert.match(html, /Open the workstation/);
  assert.match(html, /What we do not claim/);
});

test("S2 workspace pages render", async () => {
  const pages = {
    "/scan": /Drop an ultrasound image here/,
    "/ctg": /Fetal heart-rate assessment/,
    "/report": /Heart first, every reason shown/,
    "/evidence": /Every claim, with its numbers/,
  };
  for (const [path, re] of Object.entries(pages)) {
    const res = await fetch(`${BASE}${path}`);
    assert.equal(res.status, 200, path);
    assert.match(await res.text(), re, path);
  }
  const scan = await (await fetch(`${BASE}/scan`)).text();
  assert.match(scan, /Heart first\. Then the head\./);
  assert.match(scan, /What is the image\?/);
  assert.match(scan, /Pixel spacing \(head images\)/);
});

test("S3 old /model link redirects to /evidence; unknown route returns 404", async () => {
  const res = await fetch(`${BASE}/model`, { redirect: "manual" });
  assert.ok([307, 308].includes(res.status), String(res.status));
  assert.match(res.headers.get("location") ?? "", /\/evidence$/);
  assert.equal((await fetch(`${BASE}/does-not-exist`)).status, 404);
});

test("S4 pregnancy monitor routes render with the disclaimer; sample recordings are served", async () => {
  for (const path of ["/login", "/patients", "/patients/1", "/patients/1/visit/1", "/parent/1"]) {
    const res = await fetch(`${BASE}${path}`);
    assert.equal(res.status, 200, path);
    assert.match(await res.text(), /not a medical device/, path);
  }
  const csv = await fetch(`${BASE}/samples/ctg_CTU-UHB_1007_stage1.csv`);
  assert.equal(csv.status, 200);
  assert.match((await csv.text()).slice(0, 20), /^time_s,fhr,uc/);
  assert.equal((await fetch(`${BASE}/samples/heartbeat_Matonia_B1_05_60s.csv`)).status, 200);
});
