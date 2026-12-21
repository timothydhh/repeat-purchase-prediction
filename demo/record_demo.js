// Records the demo video of the Streamlit app with on-screen captions.
// Usage: (app running on :8501)  node demo/record_demo.js <out_dir>
const { chromium } = require('playwright');
const OUT = process.argv[2] || '.';
const W = 1600, H = 900;
const MEMBERS = ['Alexsandro (2802442026)', 'Edward Dior Tjandy (2802517046)', 'Nathanael Joshua Soesapto (2802394310)',
  'Nicholas Lowell Johannes (2802401676)', 'Timothy Dhanev Hasian Hutabarat (2802441950)', 'Muhammad Rasya Adel Fachrezi (2802547824)'];

function card(title, lines, sub) {
  return `<html><body style="margin:0;width:${W}px;height:${H}px;background:#0F2A43;font-family:Lato,Carlito,Calibri,sans-serif;color:#fff;display:flex;flex-direction:column;justify-content:center;padding:0 110px;box-sizing:border-box">
  <div style="width:90px;height:7px;background:#F2A33A;margin-bottom:28px"></div>
  <div style="font-size:58px;font-weight:700;line-height:1.1">${title}</div>
  ${sub ? `<div style="font-size:28px;color:#CFE9E6;margin-top:18px">${sub}</div>` : ''}
  <div style="margin-top:36px;font-size:24px;line-height:1.6;color:#B6C6D6">${lines.join('<br>')}</div></body></html>`;
}

const CAPTION_JS = `
(() => {
  if (!document.getElementById('demo-cap')) {
    const c = document.createElement('div'); c.id = 'demo-cap';
    c.style.cssText = 'position:fixed;left:50%;transform:translateX(-50%);bottom:26px;max-width:1180px;background:rgba(15,42,67,.94);color:#fff;font:600 25px/1.35 Lato,Carlito,Calibri,sans-serif;padding:14px 26px;border-radius:12px;z-index:999999;box-shadow:0 6px 24px rgba(0,0,0,.25);text-align:center;border-left:8px solid #0E8F83';
    document.body.appendChild(c);
    const k = document.createElement('div'); k.id = 'demo-cursor';
    k.style.cssText = 'position:fixed;width:22px;height:22px;border-radius:50%;background:rgba(242,163,58,.85);border:3px solid #fff;box-shadow:0 0 0 2px #F2A33A;z-index:1000000;pointer-events:none;transform:translate(-50%,-50%);left:-50px;top:-50px;transition:left .05s,top .05s';
    document.body.appendChild(k);
    document.addEventListener('mousemove', e => { k.style.left = e.clientX + 'px'; k.style.top = e.clientY + 'px'; }, true);
  }
})();`;

(async () => {
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: W, height: H }, recordVideo: { dir: OUT, size: { width: W, height: H } }, acceptDownloads: true });
  const p = await ctx.newPage();
  const wait = ms => p.waitForTimeout(ms);
  const cap = async (txt, ms) => { await p.evaluate(CAPTION_JS); await p.evaluate(t => { document.getElementById('demo-cap').innerHTML = t; }, txt); if (ms) await wait(ms); };
  const glide = async (loc, steps = 25) => { const b = await loc.boundingBox(); await p.mouse.move(b.x + b.width / 2, b.y + b.height / 2, { steps }); };
  const settle = async () => { await wait(600); await p.waitForFunction(() => !document.querySelector('[data-testid="stStatusWidget"]'), null, { timeout: 60000 }).catch(() => {}); await wait(700); };

  // 1. Title card
  await p.setContent(card('Repeat Purchase Predictor', MEMBERS, 'Application demo  ·  COMP6140001 Data Mining  ·  Class LB02'));
  await wait(4500);

  // 2. App + inputs
  await p.goto('http://localhost:8501');
  await p.waitForSelector('text=Priority contact list', { timeout: 90000 });
  await settle();
  await cap('INPUTS: transaction data, a scoring date, the model, the contact-list size and the action-tier cutoffs.', 0);
  await glide(p.getByText('Built-in sample (UCI Online Retail)', { exact: true }), 15); await wait(1000);
  await glide(p.getByText('Scoring date', { exact: true }), 15); await wait(1000);
  await glide(p.getByText('Contact list size (% of customers)', { exact: true }), 15); await wait(1000);
  await glide(p.getByText('Reminder-only from (likelihood %)', { exact: true }), 15); await wait(1200);

  // 3. Overview output
  await glide(p.getByText('Active customers', { exact: true }), 15);
  await cap('OUTPUT: all 2,454 active customers on 1 Nov 2011 get a likelihood of buying again within 30 days.', 4500);
  await glide(p.locator('.section-title', { hasText: 'Priority contact list' }), 15);
  await cap('They are ranked: the top 10% (246 customers) form the priority list, each with a recommended action.', 5000);

  // 3b. Action plan (tiered retention policy)
  const vt = p.getByText('Action plan', { exact: true });
  await glide(vt, 15); await vt.click(); await settle();
  await cap('NEW: the Action plan turns each likelihood into the cheapest action that fits.', 4000);
  await glide(p.getByText('Restock reminder', { exact: true }), 15);
  await cap('Top tier (≥ 80%): 110 habitual buyers. 95% bought anyway, so they get a reminder, not a discount.', 5500);
  await glide(p.getByText('Targeted offer', { exact: true }), 15);
  await cap('Middle tier (30–80%): undecided customers (52% bought) get the targeted offer.', 4500);
  await glide(p.getByText('Skip for now', { exact: true }), 15);
  await cap('Bottom tier (< 30%): only 27% bought, so they are skipped to save budget.', 4500);

  // 4. Customer lookup
  const v2 = p.getByText('Customer lookup', { exact: true });
  await glide(v2, 15); await v2.click(); await settle();
  const predict = p.getByRole('button', { name: 'Predict' });
  await p.getByLabel('Number of orders (90 days)').fill('10');
  await p.getByLabel('Days since last purchase').fill('3');
  await p.getByLabel('Total spend (GBP, 90 days)').fill('3000');
  await cap('Customer lookup: a loyal buyer (10 orders, last bought 3 days ago) …', 2500);
  await glide(predict, 15); await predict.click(); await settle();
  await cap('… gets 77%: middle tier, so a targeted offer.', 3500);
  await p.getByLabel('Number of orders (90 days)').fill('1');
  await p.getByLabel('Days since last purchase').fill('85');
  await p.getByLabel('Total spend (GBP, 90 days)').fill('80');
  await p.getByLabel('Units bought (90 days)').fill('40');
  await p.getByLabel('Distinct products (90 days)').fill('5');
  await p.getByLabel('Days since first purchase').fill('85');
  await cap('A new customer with one small order 85 days ago …', 2000);
  await glide(predict, 15); await predict.click(); await settle();
  await cap('… gets 9%: bottom tier, so skip for now.', 3000);

  // 5. Model performance
  const v3 = p.getByText('Model performance', { exact: true });
  await glide(v3, 15); await v3.click(); await settle();
  await glide(p.getByText('Lift vs random list', { exact: true }), 15);
  await cap('Checked against real outcomes: 86% of the top 10% bought again vs 43% overall, a lift of 2.01× (target 1.20).', 6000);
  await glide(p.getByText('Actual repeat-purchase rate by score decile', { exact: true }), 15);
  await cap('Repeat rates fall steadily from the highest to the lowest score decile: the ranking works.', 4000);

  // 6. Outro
  await p.setContent(card('Summary', [
    '• Input: transactions + date  →  Output: ranked repeat-purchase probabilities',
    '• Top 10% of customers: 86% bought again vs 43% overall (lift 2.01×)',
    '• Tiered actions: reminder for ≥ 80% (95% bought), offer for 30–80%, skip < 30%',
    '<br>Run it:  streamlit run app/app.py  (code link on the last slide)'], null));
  await wait(4500);
  await ctx.close();
  await browser.close();
  console.log('saved', await p.video().path());
})();
