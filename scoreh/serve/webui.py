"""ScoreH web chat UI — a single self-contained HTML page (inline CSS/JS).

Served at `/` by the server so the desktop launcher can open it in a browser.
Talks to /v1/chat/completions (SSE streaming), /health, /stop. No build step,
no external assets, no telemetry — pure static markup, per the workspace rules.

Front/back coordination contract (server.py):
  * POST /v1/chat/completions  body {messages[], max_tokens, temperature,
    stream:true, reasoning_effort}  -> SSE chunks {choices:[{delta:{content |
    reasoning_content}}]}, a final chunk with usage{prompt_tokens,
    completion_tokens} + tok_s, then data: [DONE].
  * reasoning_effort is the single thinking control: "off"|"low"|"high"|"xhigh".
    We deliberately send reasoning_effort ONLY (enable_thinking left null) — the
    encoder's THINKING_MAPPING resolves (None, effort) cleanly for all four, and
    sending enable_thinking alongside a conflicting effort would 400.
    The default is "low" (was "off"): on the 46-problem accuracy benchmark
    (tools/bench_accuracy.py, same greedy decode, same rp 1.05) off scores 38/46
    and low 45/46 (high 46/46), with identical deterministic repeats and the same
    decode rate; low spends ~33 output tokens per short answer instead of ~2.
    The API default stays thinking-off (reference-engine alignment); only this
    UI's default effort changes.
  * Conversation is multi-turn: we keep the full messages[] (user + assistant,
    assistant bodies carry reasoning_content back per OpenAI convention) and send
    it every turn, so context is continuous. The server is stateless per request.
  * GET /health -> {ok, caps{backend,layers,...}, warn, context_length}.
  * POST /stop cancels engine-side between tokens (idempotent when idle).
"""
from __future__ import annotations

HTML = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>ScoreH</title>
<link rel="icon" href="data:image/png;base64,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">
<style>
  :root{
    --bg:#0d1017; --bg2:#0f131b; --panel:#161b24; --panel2:#1b2130;
    --fg:#e9ebf1; --fg2:#b3bbc9; --mut:#7c8aa5;
    --acc:#5b8cff; --acc2:#4a7ae8; --acc-soft:rgba(91,140,255,.13);
    --line:#222a39; --line2:#2d3852;
    --us:#26344f; --us2:#2c3d5e;
    --ok:#3fb950; --warn:#d29922; --err:#f85149;
    --code:#0c0f16; --code-line:#1d2536;
    --r:16px; --r-sm:11px; --shadow:0 8px 30px rgba(0,0,0,.38);
    --font:-apple-system,"Segoe UI",Roboto,"PingFang SC","Microsoft YaHei",sans-serif;
    --mono:"Cascadia Code","JetBrains Mono",Consolas,"SF Mono",monospace;
    --maxw:880px;
    /* our logo (same image as the favicon): brand mark + assistant avatar */
    --logo:url("data:image/png;base64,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");
  }
  *{box-sizing:border-box}
  html,body{height:100%}
  body{margin:0;background:var(--bg);color:var(--fg);font:14.5px/1.62 var(--font);
    display:flex;flex-direction:column;overflow:hidden;
    -webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}

  /* ---------- header ---------- */
  header{display:flex;align-items:center;gap:12px;padding:11px 18px;flex:0 0 auto;
    background:linear-gradient(180deg,var(--panel),var(--bg2));
    border-bottom:1px solid var(--line);z-index:5}
  .brand{display:flex;align-items:center;gap:9px;font-weight:700;font-size:16px;letter-spacing:.3px}
  .brand .mark{width:26px;height:26px;border-radius:8px;display:block;
    background:var(--logo) center/100% 100% no-repeat;
    box-shadow:0 2px 10px rgba(91,140,255,.4)}
  .dot{width:9px;height:9px;border-radius:50%;background:#555;flex:0 0 auto;
    box-shadow:0 0 0 3px rgba(255,255,255,.04)}
  .dot.on{background:var(--ok);box-shadow:0 0 0 3px rgba(63,185,80,.16)}
  .dot.off{background:var(--err);box-shadow:0 0 0 3px rgba(248,81,73,.16)}
  .dot.busy{background:var(--warn);box-shadow:0 0 0 3px rgba(210,153,34,.16);animation:pulse 1.1s ease-in-out infinite}
  @keyframes pulse{50%{opacity:.45}}
  .meta{color:var(--mut);font-size:12px;margin-left:2px;white-space:nowrap;overflow:hidden;
    text-overflow:ellipsis;max-width:46vw}
  .spacer{flex:1}
  .hbtn{border:1px solid var(--line2);background:var(--panel2);color:var(--fg2);
    border-radius:9px;padding:6px 12px;font:inherit;font-size:12.5px;cursor:pointer;
    display:flex;align-items:center;gap:6px;transition:.15s}
  .hbtn:hover{background:#232b3d;color:var(--fg);border-color:#3a486a}
  .hbtn:disabled{opacity:.45;cursor:not-allowed}

  /* ---------- conversation ---------- */
  #log{flex:1 1 auto;overflow-y:auto;overflow-x:hidden;scroll-behavior:smooth;
    padding:26px 16px 12px}
  .empty{max-width:var(--maxw);margin:6vh auto 0;text-align:center;color:var(--mut);
    padding:0 16px;animation:fade .4s ease}
  .empty .big{font-size:22px;font-weight:700;color:var(--fg);margin-bottom:6px;letter-spacing:.3px}
  .empty .sub{font-size:13.5px;margin-bottom:22px}
  .chips{display:flex;flex-wrap:wrap;gap:9px;justify-content:center}
  .chip{border:1px solid var(--line2);background:var(--panel);color:var(--fg2);
    border-radius:999px;padding:8px 15px;font:inherit;font-size:13px;cursor:pointer;transition:.15s}
  .chip:hover{background:var(--acc-soft);border-color:var(--acc);color:var(--fg)}
  @keyframes fade{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}

  .msg{width:100%;max-width:var(--maxw);margin:0 auto 20px;display:flex;flex-direction:column;gap:6px;animation:fade .28s ease}
  .msg .who{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--mut);padding:0 4px}
  .msg .ava{width:22px;height:22px;border-radius:7px;display:grid;place-items:center;
    font-size:11px;font-weight:700;flex:0 0 auto}
  .msg.user .ava{background:var(--us2);color:#cdd8f0}
  .msg.asst .ava{background:var(--logo) center/100% 100% no-repeat}
  .bubble{border:1px solid var(--line);border-radius:var(--r);padding:12px 16px;
    box-shadow:0 2px 10px rgba(0,0,0,.18);word-break:break-word;
    /* the conversation must be selectable and copyable; the two user-select:none rules above
       stay on the buttons/menu, which should not be draggable text */
    -webkit-user-select:text;user-select:text}
  .msg.user{align-items:flex-end}
  .msg.user .bubble{background:linear-gradient(180deg,var(--us),var(--us2));
    border-color:#33456b;max-width:82%;white-space:pre-wrap;border-bottom-right-radius:6px}
  .msg.asst .bubble{background:var(--panel);max-width:100%;border-bottom-left-radius:6px}

  /* reasoning (thinking) */
  details.reason{margin:2px 0 10px;border:1px solid var(--line);border-radius:var(--r-sm);
    background:var(--bg2);overflow:hidden}
  details.reason>summary{cursor:pointer;list-style:none;padding:8px 13px;color:var(--fg2);
    font-size:12.5px;display:flex;align-items:center;gap:8px;user-select:none;transition:.15s}
  details.reason>summary::-webkit-details-marker{display:none}
  details.reason>summary:hover{background:#141926}
  /* the leading mark: blinks while 思考中… (class .blink), static once 思考完毕 */
  details.reason>summary .caret{transition:transform .2s;font-size:10px;color:var(--mut);
    animation:none}
  details.reason>summary .caret.blink{animation:blink 1s step-end infinite}
  details.reason[open]>summary .caret{transform:rotate(90deg)}
  details.reason .rbody{padding:4px 15px 12px;color:var(--mut);font-size:13px;
    white-space:pre-wrap;border-top:1px solid var(--line)}
  .thinking-tag{display:inline-flex;align-items:center;gap:6px;color:var(--acc);font-size:12px}

  /* assistant footer + actions */
  .afoot{display:flex;align-items:center;gap:8px;padding:2px 4px 0;font-size:11.5px;color:var(--mut)}
  .afoot .stat{display:flex;align-items:center;gap:5px}
  .afoot .spacer{flex:1}
  .ibtn{border:0;background:transparent;color:var(--mut);cursor:pointer;padding:4px 7px;
    border-radius:7px;font:inherit;font-size:11.5px;display:flex;align-items:center;gap:5px;transition:.15s}
  .ibtn:hover{background:var(--panel2);color:var(--fg)}
  .ibtn.copied{color:var(--ok)}

  /* ---------- markdown ---------- */
  .md>p{margin:0 0 9px}.md>p:last-child{margin-bottom:0}
  .md h1,.md h2,.md h3{font-size:1.06em;margin:14px 0 7px;font-weight:700;color:var(--fg)}
  .md ul,.md ol{margin:0 0 9px;padding-left:22px}.md li{margin:3px 0}
  .md strong{font-weight:700;color:#fff}.md em{font-style:italic}
  .md a{color:var(--acc);text-decoration:none}.md a:hover{text-decoration:underline}
  .md code.inline{background:var(--code);border:1px solid var(--code-line);border-radius:6px;
    padding:1px 6px;font-family:var(--mono);font-size:.88em;color:#a8d0ff}
  .md .codeblock{position:relative;margin:10px 0;border:1px solid var(--code-line);
    border-radius:var(--r-sm);background:var(--code);overflow:hidden}
  .md .codebar{display:flex;align-items:center;justify-content:space-between;
    padding:6px 12px;background:#111726;border-bottom:1px solid var(--code-line);
    font-size:11px;color:var(--mut)}
  .md .codebar .lang{font-family:var(--mono);letter-spacing:.4px}
  .md .copycode{border:0;background:transparent;color:var(--mut);cursor:pointer;font:inherit;
    font-size:11px;padding:2px 8px;border-radius:6px;transition:.15s}
  .md .copycode:hover{background:#1b2436;color:var(--fg)}
  .md pre{margin:0;padding:12px 14px;overflow-x:auto}
  .md pre code{font-family:var(--mono);font-size:12.8px;line-height:1.55;color:#d7e0f0;
    background:none;border:0;padding:0}
  .md blockquote{margin:9px 0;padding:2px 14px;border-left:3px solid var(--line2);color:var(--fg2)}
  .md hr{border:0;border-top:1px solid var(--line);margin:13px 0}
  .md table{border-collapse:collapse;margin:9px 0;font-size:.92em}
  .md th,.md td{border:1px solid var(--line2);padding:5px 10px}
  .md th{background:var(--panel2)}

  /* streaming caret + hint */
  .caret{display:inline-block;width:7px;height:15px;background:var(--acc);vertical-align:-2px;
    margin-left:2px;animation:blink 1s step-end infinite;border-radius:1px}
  @keyframes blink{50%{opacity:0}}
  .gen-hint{background:linear-gradient(100deg,#5a6070 25%,#c2c8d4 50%,#5a6070 75%);
    background-size:200% 100%;-webkit-background-clip:text;background-clip:text;color:transparent;
    animation:genflow 1.6s linear infinite}
  @keyframes genflow{from{background-position:200% 0}to{background-position:-200% 0}}

  /* ---------- banners ---------- */
  .err,.warn{max-width:var(--maxw);margin:0 auto;padding:0 16px;font-size:12.5px;width:100%}
  .err{color:var(--err)}.err:empty{display:none}
  .warn{color:var(--warn);padding-bottom:6px}.warn:empty{display:none}
  .err .retry{margin-left:8px;color:var(--acc);cursor:pointer;text-decoration:underline}

  /* ---------- composer ---------- */
  #bar{flex:0 0 auto;padding:12px 16px calc(12px + env(safe-area-inset-bottom));
    background:linear-gradient(0deg,var(--bg2),var(--panel));border-top:1px solid var(--line);z-index:5}
  .composer{max-width:var(--maxw);margin:0 auto;display:flex;gap:10px;align-items:flex-end}
  .inputwrap{flex:1;position:relative;display:flex;align-items:flex-end;
    background:var(--bg);border:1px solid var(--line2);border-radius:var(--r);
    transition:border-color .15s,box-shadow .15s}
  .inputwrap:focus-within{border-color:var(--acc);box-shadow:0 0 0 3px var(--acc-soft)}
  #inp{flex:1;resize:none;border:0;background:transparent;color:var(--fg);font:inherit;
    padding:12px 14px;max-height:200px;min-height:24px;line-height:1.5;outline:none}
  #inp::placeholder{color:var(--mut)}
  #effort{appearance:none;border:1px solid var(--line2);background:var(--panel2);color:var(--fg2);
    border-radius:var(--r);padding:0 12px;height:48px;font:inherit;font-size:12.5px;cursor:pointer;
    outline:none;transition:.15s;flex:0 0 auto}
  #effort:hover{border-color:#3a486a;color:var(--fg)}
  #effort:focus{border-color:var(--acc)}
  #send{flex:0 0 auto;width:48px;height:48px;border:0;border-radius:var(--r);cursor:pointer;
    background:linear-gradient(135deg,var(--acc),var(--acc2));color:#fff;font-size:18px;
    display:grid;place-items:center;transition:.15s;box-shadow:0 3px 12px rgba(91,140,255,.35)}
  #send:hover{filter:brightness(1.1)}
  #send:disabled{background:#2a3140;color:#68707f;cursor:not-allowed;box-shadow:none}
  #send.stop{background:linear-gradient(135deg,#d03536,#b62324);box-shadow:0 3px 12px rgba(208,53,54,.35)}
  .hintline{max-width:var(--maxw);margin:7px auto 0;font-size:11px;color:var(--mut);
    display:flex;gap:14px;justify-content:center}
  .hintline kbd{background:var(--panel2);border:1px solid var(--line2);border-radius:5px;
    padding:0 5px;font-family:var(--mono);font-size:10px}

  /* ---------- more menu ---------- */
  /* 倒角方块（切角方印）按钮：SVG 画切角外形 + 三点，固定在左下角 */
  #moreBtn{position:fixed;left:16px;bottom:16px;z-index:60;width:44px;height:44px;padding:0;border:0;
    background:transparent;color:#cdd3de;cursor:pointer;display:flex;align-items:center;
    justify-content:center;filter:drop-shadow(0 6px 16px rgba(0,0,0,.45));transition:.15s}
  #moreBtn svg{display:block;overflow:visible}
  #moreBtn .mbshape{fill:rgba(28,33,48,.86);stroke:rgba(255,255,255,.12);stroke-width:1.4;transition:.15s}
  #moreBtn:hover{color:#fff;transform:translateY(-1px)}
  #moreBtn:hover .mbshape{fill:rgba(44,52,72,.94);stroke:rgba(255,255,255,.24)}
  #moreBtn .mbdot{fill:currentColor}
  #moreMenu{position:fixed;left:16px;bottom:68px;z-index:60;min-width:200px;
    background:rgba(19,23,33,.96);backdrop-filter:blur(22px) saturate(1.4);
    -webkit-backdrop-filter:blur(22px) saturate(1.4);border:1px solid rgba(255,255,255,.09);
    border-radius:14px;padding:6px;box-shadow:var(--shadow);display:none}
  #moreMenu.open{display:block;animation:fade .16s ease}
  .moreItem{display:flex;align-items:center;gap:11px;padding:10px 13px;border-radius:9px;
    cursor:pointer;color:var(--fg);font-size:13.5px;user-select:none;transition:.12s}
  .moreItem:hover{background:rgba(255,255,255,.08)}
  .moreItem .mico{font-size:16px;width:22px;text-align:center;opacity:.9}
  .moreItem .dange:hover{color:var(--err)}

  /* narrow window: the composer fills the footer, so keep the more button above it */
  @media (max-width:1016px){
    #moreBtn{bottom:104px;left:16px}#moreMenu{bottom:156px}
  }

  /* ---------- GX account dock (left, beside the chamfered more button) ---------- */
  #accountDock{position:fixed;left:68px;bottom:16px;z-index:60}
  #accountBtn{display:flex;align-items:center;gap:8px;height:44px;max-width:186px;padding:0 14px 0 8px;
    border:1px solid rgba(255,255,255,.12);border-radius:999px;cursor:pointer;font:inherit;
    color:var(--fg);font-size:12.5px;letter-spacing:.2px;user-select:none;
    background:linear-gradient(180deg,rgba(28,33,48,.88),rgba(19,23,33,.88));
    backdrop-filter:blur(18px) saturate(1.35);-webkit-backdrop-filter:blur(18px) saturate(1.35);
    box-shadow:0 6px 20px rgba(0,0,0,.42);transition:.15s}
  #accountBtn:hover{border-color:rgba(255,255,255,.24);color:#fff;
    background:linear-gradient(180deg,rgba(40,48,68,.94),rgba(25,31,46,.94))}
  #accountBtn.signed{border-color:rgba(91,140,255,.38)}
  @media (max-width:1016px){#accountDock{bottom:104px}}
  /* Between 1017 and ~1404px the centered composer would run underneath the fixed
     dock (68..254px), covering the effort select / input box. Inset the footer there
     so the capsule keeps its bottom-left spot without hiding any control. */
  @media (min-width:1017px) and (max-width:1404px){#bar{padding-left:262px}}
  .acct-ava{width:28px;height:28px;border-radius:50%;display:inline-grid;place-items:center;flex:0 0 auto;
    background:linear-gradient(135deg,#2b3a5c,#1b2538);color:#d6e1fb;font-size:12px;font-weight:700;
    border:1px solid rgba(255,255,255,.12);text-transform:uppercase;user-select:none}
  .acct-ava.on{background:linear-gradient(135deg,var(--acc),var(--acc2));color:#fff;border-color:transparent}
  .acct-ava.big{width:48px;height:48px;font-size:19px}
  .acct-name{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;user-select:none}
  #moreAccountLbl{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .moreSep{height:1px;margin:4px 8px;background:rgba(255,255,255,.08)}

  /* ---------- modals (GX account + batch queue) ---------- */
  [hidden]{display:none!important}
  .modal{position:fixed;inset:0;z-index:100;display:none;align-items:center;justify-content:center;
    padding:18px;background:rgba(4,7,12,.68);backdrop-filter:blur(5px);-webkit-backdrop-filter:blur(5px)}
  .modal.open{display:flex;animation:fade .16s ease}
  .modal-card{width:100%;max-height:calc(100vh - 36px);overflow-y:auto;padding:18px 20px 20px;
    border:1px solid rgba(255,255,255,.1);border-radius:18px;color:var(--fg);
    background:linear-gradient(180deg,rgba(24,30,43,.985),rgba(15,19,28,.985));
    box-shadow:0 26px 80px rgba(0,0,0,.62);backdrop-filter:blur(24px) saturate(1.3);
    -webkit-backdrop-filter:blur(24px) saturate(1.3);user-select:none}
  .acct-card{max-width:470px}
  .batch-card{max-width:860px}
  .modal-head{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:12px}
  .modal-title{font-size:15px;font-weight:700;letter-spacing:.3px;min-width:0;overflow:hidden;
    text-overflow:ellipsis;white-space:nowrap}
  .modal-x{width:30px;height:30px;flex:0 0 auto;border:1px solid var(--line2);border-radius:9px;background:var(--panel2);
    color:var(--fg2);cursor:pointer;font:inherit;font-size:13px;line-height:1;padding:0;user-select:none;transition:.15s}
  .modal-x:hover{background:#232b3d;color:var(--fg);border-color:#3a486a}
  .pbtn{border:1px solid var(--line2);background:var(--panel2);color:var(--fg);border-radius:10px;padding:8px 14px;
    font:inherit;font-size:13px;cursor:pointer;transition:.15s;user-select:none;white-space:nowrap}
  .pbtn:hover{background:#232b3d;border-color:#3a486a}
  .pbtn:disabled{opacity:.42;cursor:not-allowed}
  .pbtn.primary{background:linear-gradient(135deg,var(--acc),var(--acc2));border-color:transparent;color:#fff;font-weight:600}
  .pbtn.primary:hover{filter:brightness(1.08)}
  .pbtn.primary:disabled{filter:none}
  .pbtn.danger{color:#ff9b96;border-color:rgba(248,81,73,.38)}
  .pbtn.danger:hover{background:rgba(248,81,73,.12);border-color:rgba(248,81,73,.6)}
  .pbtn.wide{width:100%;padding:10px 14px}
  .linkbtn{border:0;background:none;color:var(--acc);font:inherit;font-size:inherit;padding:0;cursor:pointer;
    text-decoration:underline}
  .linkbtn:hover{color:#8fb2ff}
  .field{display:flex;flex-direction:column;gap:5px;min-width:0}
  .flabel{font-size:12px;color:var(--fg2)}
  .fopt{color:var(--mut);font-size:11px}
  .field input,.field select{width:100%;height:38px;padding:0 11px;border:1px solid var(--line2);border-radius:10px;
    background:var(--bg);color:var(--fg);font:inherit;font-size:13px;outline:none;
    transition:border-color .15s,box-shadow .15s}
  .field input:focus,.field select:focus{border-color:var(--acc);box-shadow:0 0 0 3px var(--acc-soft)}
  .field input::placeholder{color:var(--mut)}
  .field select{appearance:none;cursor:pointer;padding-right:28px;
    background-image:linear-gradient(45deg,transparent 50%,var(--mut) 50%),linear-gradient(135deg,var(--mut) 50%,transparent 50%);
    background-position:calc(100% - 16px) 17px,calc(100% - 11px) 17px;background-size:5px 5px,5px 5px;background-repeat:no-repeat}
  .acct-notice{font-size:12.5px;line-height:1.6;border:1px solid var(--line2);border-radius:10px;padding:8px 11px;
    margin-bottom:12px;background:var(--panel);color:var(--fg2);user-select:text;word-break:break-word;white-space:pre-wrap}
  .acct-notice.warn{color:#e8c681;border-color:rgba(210,153,34,.38);background:rgba(210,153,34,.08)}
  .acct-notice.err{color:#ffb1ad;border-color:rgba(248,81,73,.42);background:rgba(248,81,73,.08)}
  .acct-notice.ok{color:#8fda9a;border-color:rgba(63,185,80,.36);background:rgba(63,185,80,.08)}
  .acct-tabs{display:flex;gap:4px;padding:4px;margin-bottom:13px;border:1px solid var(--line);
    border-radius:12px;background:var(--bg)}
  .acct-tab{flex:1;border:0;border-radius:9px;background:transparent;color:var(--fg2);padding:8px 10px;
    font:inherit;font-size:13px;cursor:pointer;transition:.15s;user-select:none}
  .acct-tab:hover{color:var(--fg)}
  .acct-tab.on{background:var(--panel2);color:var(--fg);box-shadow:0 2px 8px rgba(0,0,0,.3)}
  .acct-form{display:flex;flex-direction:column;gap:11px}
  .acct-tip{font-size:12.5px;line-height:1.62;color:var(--fg2);padding:8px 11px;border:1px solid var(--line);
    border-radius:10px;background:var(--panel)}
  .acct-err{font-size:12.5px;line-height:1.55;color:#ffb1ad;word-break:break-word;user-select:text}
  .acct-err:empty{display:none}
  .acct-switch{font-size:12.5px;color:var(--mut);text-align:center}
  .alinkbox{margin-top:2px;padding:9px 11px;border-radius:10px;font-size:12px;
    color:var(--mut);background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07)}
  .alinkbox summary{cursor:pointer;color:var(--acc);font-weight:600}
  .alinkbox .field{margin-top:9px}
  .alinkbox .pbtn{width:100%;margin-top:8px}
  .agrees{display:flex;flex-direction:column;gap:7px}
  .agree{display:flex;align-items:flex-start;gap:8px;font-size:12.5px;line-height:1.55;color:var(--fg2);cursor:pointer}
  .agree input[type=checkbox]{width:15px;height:15px;flex:0 0 auto;margin:2px 0 0;accent-color:var(--acc);cursor:pointer}
  .agree a{color:var(--acc);text-decoration:none}
  .agree a:hover{text-decoration:underline}
  .acct-privacy{font-size:11.5px;line-height:1.62;color:var(--mut);margin-top:13px;padding-top:11px;
    border-top:1px solid var(--line);user-select:text}
  .acct-profile{display:flex;align-items:center;gap:12px;padding:2px 0 14px}
  .acct-who{flex:1;min-width:0}
  .acct-uname{font-size:16px;font-weight:700;color:var(--fg);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .acct-sub{font-size:12px;color:var(--mut);margin-top:2px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .acct-pill{flex:0 0 auto;font-size:11.5px;padding:2px 9px;border-radius:999px;border:1px solid var(--line2);user-select:none}
  .acct-pill.on{color:#8fda9a;border-color:rgba(63,185,80,.4);background:rgba(63,185,80,.08)}
  .acct-pill.off{color:#e8c681;border-color:rgba(210,153,34,.38);background:rgba(210,153,34,.08)}
  .acct-facts{border:1px solid var(--line);border-radius:12px;background:var(--bg2);overflow:hidden;margin-bottom:14px}
  .acct-facts:empty{display:none}
  .acct-fact{display:flex;justify-content:space-between;gap:14px;padding:9px 12px;font-size:12.5px;
    border-bottom:1px solid var(--line)}
  .acct-fact:last-child{border-bottom:0}
  .acct-fact .k{color:var(--mut);flex:0 0 auto}
  .acct-fact .v{color:var(--fg);text-align:right;word-break:break-all;user-select:text}
  .acct-actions{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px}
  .acct-support{font-size:12.5px;line-height:1.68;color:var(--fg2);padding:10px 12px;border:1px solid var(--line);
    border-radius:12px;background:var(--panel);margin-bottom:12px;user-select:text}
  .acct-support a{color:var(--acc);text-decoration:none;white-space:nowrap}
  .acct-support a:hover{text-decoration:underline}

  /* ---------- batch queue modal ---------- */
  .batch-note{font-size:12px;line-height:1.62;color:var(--fg2);padding:8px 11px;border:1px solid var(--line);
    border-radius:10px;background:var(--panel);margin-bottom:12px;user-select:text}
  .batch-grid{display:grid;grid-template-columns:minmax(0,1.08fr) minmax(0,.92fr);gap:18px}
  .batch-col{min-width:0}
  .batch-h{font-size:12px;font-weight:600;letter-spacing:.3px;color:var(--fg2);margin:12px 0 8px}
  .batch-grid .batch-h{margin-top:0}
  .batch-filerow input[type=file]{width:100%;max-width:100%;font:inherit;font-size:12.5px;color:var(--fg2);cursor:pointer}
  .batch-filerow input[type=file]::file-selector-button{border:1px solid var(--line2);background:var(--panel2);color:var(--fg);
    border-radius:9px;padding:6px 12px;margin-right:10px;font:inherit;font-size:12.5px;cursor:pointer;transition:.15s}
  .batch-filerow input[type=file]::file-selector-button:hover{background:#232b3d;border-color:#3a486a}
  .batch-filehint{font-size:11.5px;line-height:1.55;color:var(--mut);margin:6px 0 9px}
  #batchPrompt{display:block;width:100%;min-height:70px;max-height:200px;resize:vertical;padding:9px 11px;
    border:1px solid var(--line2);border-radius:10px;background:var(--bg);color:var(--fg);font:inherit;font-size:13px;
    line-height:1.55;outline:none;transition:border-color .15s,box-shadow .15s}
  #batchPrompt:focus{border-color:var(--acc);box-shadow:0 0 0 3px var(--acc-soft)}
  #batchPrompt::placeholder{color:var(--mut)}
  .batch-pastebtns{display:flex;justify-content:flex-end;margin:7px 0 10px}
  .batch-pendinghead{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:12px;
    color:var(--fg2);margin-bottom:6px}
  .batch-count{font-family:var(--mono);font-size:11px;color:var(--mut);padding:1px 7px;border:1px solid var(--line);
    border-radius:999px}
  .batch-count.full{color:var(--warn);border-color:rgba(210,153,34,.4)}
  #batchPending{max-height:210px;overflow-y:auto;border:1px solid var(--line);border-radius:11px;background:var(--bg2);
    padding:5px 7px}
  .batch-empty{font-size:12px;line-height:1.6;color:var(--mut);text-align:center;padding:12px 8px}
  .bp-row{padding:7px 4px;border-bottom:1px solid var(--line)}
  .bp-row:last-child{border-bottom:0}
  .bp-top{display:flex;align-items:center;gap:8px}
  .bp-name{flex:1;min-width:0;font-size:12.5px;color:var(--fg);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .bp-meta{flex:0 0 auto;font-size:11px;color:var(--mut)}
  .bp-del{flex:0 0 auto;border:0;background:transparent;color:var(--mut);font:inherit;font-size:11.5px;cursor:pointer;
    padding:2px 7px;border-radius:6px;user-select:none}
  .bp-del:hover{background:rgba(248,81,73,.12);color:#ffb1ad}
  .bp-prev{margin-top:2px;font-size:11.5px;color:var(--mut);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
    user-select:text}
  .batch-opts{display:flex;flex-direction:column;gap:10px}
  .batch-fixed{font-size:11.5px;line-height:1.55;color:var(--mut)}
  .batch-msg{margin:8px 0 2px;font-size:12.5px;line-height:1.55;color:var(--fg2);word-break:break-word;user-select:text}
  .batch-msg:empty{display:none}
  .batch-msg.err{color:#ffb1ad}.batch-msg.ok{color:#8fda9a}.batch-msg.info{color:var(--fg2)}
  .batch-actions{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0 4px}
  .batch-status{border:1px solid var(--line);border-radius:12px;background:var(--bg2);padding:10px 12px;
    min-height:42px;font-size:12.5px;color:var(--fg2);user-select:text}
  .bs-head{display:flex;flex-wrap:wrap;gap:4px 10px;align-items:center}
  .bs-counts{font-size:12px;color:var(--fg2)}
  .bs-running{margin-top:6px;font-size:12.5px;color:var(--acc);font-weight:600;word-break:break-word}
  .bs-cancel{margin-top:6px;font-size:12.5px;color:var(--warn);font-weight:600}
  .bs-err{margin-top:6px;font-size:12px;color:#ffb1ad;word-break:break-word}
  .bs-empty{margin-top:6px;font-size:12px;color:var(--mut);line-height:1.55}
  .bs-dir{margin-top:8px;font-size:11px;line-height:1.5;color:var(--mut);word-break:break-all;
    font-family:var(--mono);user-select:text}
  .bj-list{margin-top:8px;border-top:1px solid var(--line);padding-top:2px}
  .bj-row{padding:7px 0;border-bottom:1px solid var(--line)}
  .bj-row:last-child{border-bottom:0}
  .bj-line{display:flex;flex-wrap:wrap;align-items:center;gap:4px 8px}
  .bj-state{flex:0 0 auto;font-size:11px;padding:1px 8px;border:1px solid var(--line2);border-radius:999px;
    color:var(--fg2);white-space:nowrap}
  .bj-state.running{color:#a9c2ff;border-color:rgba(91,140,255,.5);background:var(--acc-soft)}
  .bj-state.done{color:#8fda9a;border-color:rgba(63,185,80,.4);background:rgba(63,185,80,.07)}
  .bj-state.error{color:#ffb1ad;border-color:rgba(248,81,73,.42);background:rgba(248,81,73,.07)}
  .bj-state.cancelled{color:var(--mut)}
  .bj-state.queued{color:#e8c681;border-color:rgba(210,153,34,.36)}
  .bj-name{min-width:0;font-size:12.5px;color:var(--fg);word-break:break-all}
  .bj-meta{font-size:11px;color:var(--mut);white-space:nowrap}
  .bj-prev{margin-top:3px;font-size:11.5px;color:var(--mut);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
    user-select:text}
  .bj-err{margin-top:3px;font-size:11.5px;color:#ffb1ad;word-break:break-word;user-select:text}
  .bj-path{margin-top:3px;font-size:11px;line-height:1.5;color:var(--mut);font-family:var(--mono);
    word-break:break-all;user-select:text}

  /* ---------- toast ---------- */
  #toast{position:fixed;left:50%;bottom:86px;z-index:120;max-width:min(92vw,580px);padding:9px 15px;
    border:1px solid rgba(255,255,255,.14);border-radius:11px;background:rgba(20,25,36,.97);
    color:var(--fg);font-size:12.5px;line-height:1.55;box-shadow:0 12px 34px rgba(0,0,0,.55);
    transform:translate(-50%,8px);opacity:0;pointer-events:none;transition:opacity .18s,transform .18s;
    word-break:break-word}
  #toast.show{opacity:1;transform:translate(-50%,0)}
  #toast.err{color:#ffb1ad;border-color:rgba(248,81,73,.42)}
  #toast.ok{color:#8fda9a;border-color:rgba(63,185,80,.36)}

  /* ---------- scrollbars + responsive ---------- */
  ::-webkit-scrollbar{width:10px;height:10px}
  ::-webkit-scrollbar-thumb{background:#2a3242;border-radius:6px;border:2px solid var(--bg)}
  ::-webkit-scrollbar-thumb:hover{background:#36405a}
  ::-webkit-scrollbar-track{background:transparent}
  @media (max-width:640px){
    #log{padding:18px 10px 8px}.msg.user .bubble{max-width:92%}
    .meta{max-width:34vw}.hintline{display:none}#effort{padding:0 8px}
    #moreBtn{bottom:12px;left:10px}#moreMenu{left:10px;bottom:62px}
    /* on phones the two buttons get their own row under the composer, so the
       capsule can sit beside the more button at bottom:12 without covering it */
    #bar{padding-bottom:calc(64px + env(safe-area-inset-bottom))}
    #accountDock{left:64px;bottom:12px}
  }
  @media (max-width:720px){
    .modal{padding:10px}.modal-card{padding:15px 14px 16px;max-height:calc(100vh - 20px);border-radius:15px}
    .batch-grid{grid-template-columns:1fr;gap:2px}
  }
  @media (prefers-reduced-motion:reduce){
    *{animation-duration:.001s!important;transition-duration:.001s!important;scroll-behavior:auto}
  }
  :focus-visible{outline:2px solid var(--acc);outline-offset:2px}
</style>
</head>
<body>
<header>
  <div class="brand"><span class="mark" aria-hidden="true"></span>ScoreH</div>
  <span class="dot" id="dot" title="引擎状态"></span>
  <span class="meta" id="meta">连接中…</span>
  <span class="spacer"></span>
  <button class="hbtn" id="newChat" title="开始新对话">✚ 新对话</button>
</header>

<main id="log" role="log" aria-live="polite" aria-label="对话"></main>

<div class="err" id="err" role="alert"></div>
<div class="warn" id="warn"></div>

<footer id="bar">
  <div class="composer">
    <select id="effort" title="思考档位（reasoning effort）" aria-label="思考档位">
      <option value="off">思考 · 关（最快；简单问答）</option>
      <option value="low">思考 · 低（省时；46 题 45/46）</option>
      <option value="high" selected>思考 · 高（质量优先 · 默认；46 题 46/46）</option>
      <option value="xhigh">思考 · 极高</option>
    </select>
    <div class="inputwrap">
      <textarea id="inp" rows="1" placeholder="输入消息…  Enter 发送 · Shift+Enter 换行"
        aria-label="消息输入"></textarea>
    </div>
    <button id="send" title="发送" aria-label="发送">➤</button>
  </div>
  <div class="hintline">
    <span><kbd>Enter</kbd> 发送</span><span><kbd>Shift</kbd>+<kbd>Enter</kbd> 换行</span>
    <span id="engineHint"></span>
    <span>© 2026 大连圣核科技有限公司</span>
  </div>
</footer>

<button id="moreBtn" title="更多选项" aria-label="更多选项" aria-haspopup="menu"><svg viewBox="0 0 44 44" width="44" height="44" aria-hidden="true"><path class="mbshape" d="M9.5 1.5H34.5L42.5 9.5V34.5L34.5 42.5H9.5L1.5 34.5V9.5Z"/><circle class="mbdot" cx="14" cy="22" r="2.3"/><circle class="mbdot" cx="22" cy="22" r="2.3"/><circle class="mbdot" cx="30" cy="22" r="2.3"/></svg></button>
<div id="moreMenu" role="menu"></div>

<div id="accountDock">
  <button id="accountBtn" type="button" aria-haspopup="dialog" aria-controls="accountModal" aria-expanded="false" title="GX 账号">
    <span class="acct-ava" id="acctAva" aria-hidden="true">G</span>
    <span class="acct-name" id="acctName">登录 / 注册</span>
  </button>
</div>
<div id="toast" role="status" aria-live="polite"></div>

<div id="accountModal" class="modal" role="dialog" aria-modal="true" aria-labelledby="acctTitle" aria-hidden="true">
  <div class="modal-card acct-card">
    <div class="modal-head">
      <div class="modal-title" id="acctTitle">GX 账号</div>
      <button class="modal-x" id="acctClose" type="button" aria-label="关闭账号窗口" title="关闭">✕</button>
    </div>
    <div id="acctNotice" class="acct-notice" role="status" aria-live="polite" hidden></div>
    <div id="accountOut">
      <div class="acct-tabs" role="tablist" aria-label="GX 账号">
        <button class="acct-tab on" id="tabLogin" type="button" role="tab" aria-selected="true" aria-controls="loginForm">登录</button>
        <button class="acct-tab" id="tabRegister" type="button" role="tab" aria-selected="false" aria-controls="registerForm">注册</button>
      </div>
      <form id="loginForm" class="acct-form" role="tabpanel" aria-labelledby="tabLogin" autocomplete="on" novalidate>
        <label class="field"><span class="flabel">账号 / 邮箱</span>
          <input id="loginUser" name="login" type="text" autocomplete="username" maxlength="254" placeholder="GX 账号或邮箱"></label>
        <label class="field"><span class="flabel">密码</span>
          <input id="loginPass" name="password" type="password" autocomplete="current-password" maxlength="256" placeholder="密码"></label>
        <label class="field"><span class="flabel">两步验证码 <span class="fopt">选填</span></span>
          <input id="loginCode" name="code" type="text" inputmode="numeric" autocomplete="one-time-code" maxlength="16" placeholder="已开启 2FA 时填写"></label>
        <div class="acct-err" id="loginError" role="alert"></div>
        <div id="loginRetryHint" style="margin:2px 0 8px;font-size:12px;line-height:1.5;opacity:.72">
          登录失败会保留账号；可修改用户名/邮箱与密码后重新点击登录，无需关闭窗口。</div>
        <button class="pbtn primary wide" id="loginSubmit" type="submit">登录</button>
        <div class="acct-switch">还没有账号？<button class="linkbtn" id="toRegister" type="button">注册</button></div>
        <details class="alinkbox" id="linkDetails">
          <summary>已登录凌美核心？用关联码登录</summary>
          <label class="field"><span class="flabel">凌美核心生成的关联码</span>
            <input id="linkCode" name="link_code" type="text" autocomplete="one-time-code"
                   autocapitalize="characters" spellcheck="false" maxlength="16"
                   placeholder="在凌美核心「关联 ScoreH」处获取，如 ABCD-EFGH"></label>
          <div class="acct-err" id="linkError" role="alert"></div>
          <button class="pbtn" id="linkSubmit" type="button">使用关联码登录</button>
        </details>
      </form>
      <form id="registerForm" class="acct-form" role="tabpanel" aria-labelledby="tabRegister" autocomplete="on" novalidate hidden>
        <div class="acct-tip">GX星云当前开放注册，填写邮箱即可，无需邀请码；注册后需查收验证邮件（未验证不能发帖）。</div>
        <label class="field"><span class="flabel">用户名 <span class="fopt">2–20 个字符</span></span>
          <input id="regUser" name="username" type="text" autocomplete="username" maxlength="40" placeholder="2–20 个字符"></label>
        <label class="field"><span class="flabel">邮箱</span>
          <input id="regEmail" name="email" type="email" autocomplete="email" maxlength="254" placeholder="name@example.com"></label>
        <label class="field"><span class="flabel">密码 <span class="fopt">至少 8 位，含字母和数字</span></span>
          <input id="regPass" name="password" type="password" autocomplete="new-password" maxlength="256" placeholder="至少 8 位，含字母和数字"></label>
        <label class="field"><span class="flabel">确认密码</span>
          <input id="regPass2" name="password_confirm" type="password" autocomplete="new-password" maxlength="256" placeholder="再输入一次密码"></label>
        <label class="field"><span class="flabel">邀请码 <span class="fopt">选填，仅站点要求时填写</span></span>
          <input id="regInvite" name="invite" type="text" autocomplete="off" maxlength="128" placeholder="没有可留空"></label>
        <div class="agrees">
          <label class="agree"><input type="checkbox" id="regTerms"> <span>我已阅读并同意 <a href="https://www.gx.link/bbs/terms" target="_blank" rel="noopener noreferrer">《GX星云协议》</a></span></label>
          <label class="agree"><input type="checkbox" id="regPrivacy"> <span>我已阅读并同意 <a href="https://www.gx.link/bbs/privacy" target="_blank" rel="noopener noreferrer">《个人信息处理规则》</a></span></label>
          <label class="agree"><input type="checkbox" id="regContent"> <span>我已阅读并同意 <a href="https://www.gx.link/bbs/terms#content" target="_blank" rel="noopener noreferrer">《GX星云内容规范》</a></span></label>
        </div>
        <div class="acct-err" id="regError" role="alert"></div>
        <button class="pbtn primary wide" id="regSubmit" type="submit">创建账号</button>
        <div class="acct-switch">已有账号？<button class="linkbtn" id="toLogin" type="button">登录</button></div>
      </form>
      <div class="acct-privacy">账号注册/登录只与 GX星云通信，密码不保存；本地对话与模型推理仍在本机。</div>
    </div>
    <div id="accountIn" hidden>
      <div class="acct-profile">
        <span class="acct-ava big on" id="acctBigAva" aria-hidden="true">G</span>
        <div class="acct-who">
          <div class="acct-uname" id="acctUserName"></div>
          <div class="acct-sub" id="acctUserSub"></div>
        </div>
        <span class="acct-pill" id="acctOnline"></span>
      </div>
      <div class="acct-facts" id="acctFacts"></div>
      <div class="acct-actions">
        <button class="pbtn primary" id="acctBatch" type="button">批量任务队列</button>
        <button class="pbtn" id="acctRefresh" type="button">刷新状态</button>
        <button class="pbtn danger" id="acctLogout" type="button">退出登录</button>
      </div>
      <div class="acct-support">
        <div><b>ScoreH 是免费本地引擎；完整能力在凌美核心。</b>想要记忆、Agent 工作台、团队协作与完整账号？请使用凌美核心（0.1.0 稳定版）；启动 ScoreH 后在凌美核心「本地主力引擎」选择 ScoreH 即可关联。 <a href="https://www.gx.link/lm/" target="_blank" rel="noopener noreferrer">获取凌美核心 →</a></div>
        <div>支持 GX_LINK：GX星云 Cor 是站内支持/消费入口（当前不含 ScoreH 专属权益）；ScoreH 本地推理不强制付费，不单独售卖 Pro / 云同步。与凌美核心同时登录：两边各用独立设备 Key，不会互相顶号；每账号最多 5 把有效 Key，可在 <a href="https://www.gx.link/bbs/cor" target="_blank" rel="noopener noreferrer">GX星云 /cor</a> 管理。</div>
      </div>
      <div class="acct-privacy">账号注册/登录只与 GX星云通信，密码不保存；本地对话与模型推理仍在本机。</div>
    </div>
  </div>
</div>

<div id="batchModal" class="modal" role="dialog" aria-modal="true" aria-labelledby="batchTitle" aria-hidden="true">
  <div class="modal-card batch-card">
    <div class="modal-head">
      <div class="modal-title" id="batchTitle">批量任务</div>
      <button class="modal-x" id="batchClose" type="button" aria-label="关闭批量任务窗口" title="关闭">✕</button>
    </div>
    <div class="batch-note">批量任务由当前 GX 账号解锁与归属；推理在本机 ScoreH 完成，提示词与结果保存在本机的批量任务目录，不会由本页面上传到 GX星云。请仅提交你有权处理的内容。</div>
    <div class="batch-grid">
      <section class="batch-col">
        <h3 class="batch-h">添加任务</h3>
        <div class="batch-filerow"><input type="file" id="batchFiles" multiple accept=".txt,.md,.markdown,.prompt,text/plain,text/markdown" aria-label="选择任务文件"></div>
        <div class="batch-filehint">支持 .txt / .md / .markdown / .prompt，按 UTF-8 读取；单个文件 ≤200,000 字符，空文件自动跳过；最多 20 个待办。</div>
        <textarea id="batchPrompt" rows="3" placeholder="粘贴单条提示词…（Enter 换行，Ctrl+Enter 加入待办；不会发送到聊天）" aria-label="粘贴单条提示词"></textarea>
        <div class="batch-pastebtns"><button class="pbtn" id="batchAdd" type="button">加入待办</button></div>
        <div class="batch-pendinghead"><span>待办任务</span><span class="batch-count" id="batchCount">0 / 20</span></div>
        <div id="batchPending" class="batch-pending"></div>
      </section>
      <section class="batch-col">
        <h3 class="batch-h">队列选项</h3>
        <div class="batch-opts">
          <label class="field"><span class="flabel">思考档位</span>
            <select id="batchEffort">
              <option value="off">off · 关闭</option>
              <option value="low" selected>low · 低（默认）</option>
              <option value="high">high · 高</option>
              <option value="xhigh">xhigh · 极高</option>
            </select></label>
          <label class="field"><span class="flabel">最大输出 tokens <span class="fopt">1–8192</span></span>
            <input id="batchMaxTokens" type="number" min="1" max="8192" step="1" value="1024" inputmode="numeric"></label>
          <label class="field"><span class="flabel">温度 <span class="fopt">0–2，默认 0</span></span>
            <input id="batchTemp" type="number" min="0" max="2" step="0.1" value="0" inputmode="decimal"></label>
          <div class="batch-fixed">repetition_penalty 固定 1.05；队列按待办顺序串行执行。运行中再次点「开始队列」会把新待办追加到当前队列。</div>
        </div>
      </section>
    </div>
    <div id="batchMsg" class="batch-msg" role="status" aria-live="polite"></div>
    <div class="batch-actions">
      <button class="pbtn primary" id="batchStart" type="button">开始队列</button>
      <button class="pbtn" id="batchCancel" type="button">取消队列</button>
      <button class="pbtn" id="batchRefresh" type="button">刷新</button>
      <button class="pbtn" id="batchFolder" type="button">打开结果文件夹</button>
      <button class="pbtn" id="batchClose2" type="button">关闭</button>
    </div>
    <h3 class="batch-h">运行状态</h3>
    <div id="batchStatus" class="batch-status" aria-live="polite"></div>
  </div>
</div>

<script>
"use strict";
/* ============================ state ============================ */
const log = document.getElementById('log');
const inp = document.getElementById('inp');
const sendBtn = document.getElementById('send');
const errBox = document.getElementById('err');
const warnBox = document.getElementById('warn');
const dot = document.getElementById('dot');
const meta = document.getElementById('meta');
const effortSel = document.getElementById('effort');
const newChatBtn = document.getElementById('newChat');
const engineHint = document.getElementById('engineHint');

let messages = [];          // full conversation (multi-turn context)
let busy = false;           // a generation is in flight
let stopped = false;        // user hit stop
let ac = null;              // AbortController for the SSE stream
let autoScroll = true;      // stick to bottom unless user scrolled up

const SUGGESTIONS = [
  '9.11 和 9.9 哪个大？只回答结论。',
  '用 Python 写一个带测试的冒泡排序。',
  '简要解释注意力机制是如何工作的。',
  '把这句话翻译成英文：今天天气很好。',
];

/* ============================ helpers ============================ */
function el(tag, cls, text){ const e=document.createElement(tag);
  if(cls) e.className=cls; if(text!=null) e.textContent=text; return e; }
function esc(s){ return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;')
  .replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }
function fmtCtx(n){ n=n||0; return n>=1048576 ? Math.round(n/1048576)+'M'
  : n>=1024 ? Math.round(n/1024)+'K' : String(n); }
function nearBottom(){ return log.scrollHeight - log.scrollTop - log.clientHeight < 80; }
function scrollBottom(force){ if(force||autoScroll) log.scrollTop = log.scrollHeight; }
log.addEventListener('scroll', ()=>{ autoScroll = nearBottom(); });

/* ---- lightweight, XSS-safe markdown (escape first, then transform) ---- */
function mdInline(s){
  // Inline code and [text](url) links are parked in placeholders so the bare-URL
  // linkifier can never touch code spans or an already-built anchor.
  const held=[];
  const hold=html=>{ held.push(html); return '\u0001H'+held.length+'\u0001'; };
  s=s.replace(/`([^`]+)`/g,(m,c)=>hold('<code class="inline">'+c+'</code>'));
  s=s.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g,
    (m,t,u)=>hold('<a href="'+u+'" target="_blank" rel="noopener noreferrer">'+t+'</a>'));
  s=s.replace(/(^|[\s(（])((?:https?:\/\/|www\.)[^\s<>"'()（）\u0001]+)/g,(m,pre,u)=>{
    let trail='';
    while(/[.,;:!?。，；：！？、]$/.test(u)){ trail=u.slice(-1)+trail; u=u.slice(0,-1); }
    if(!u) return m;
    const href=/^https?:\/\//i.test(u)?u:'https://'+u;
    return pre+hold('<a href="'+href+'" target="_blank" rel="noopener noreferrer">'+u+'</a>')+trail;
  });
  s=s.replace(/\*\*([^*]+)\*\*/g,'<strong>$1</strong>')
    .replace(/(^|[^*])\*([^*\n]+)\*/g,'$1<em>$2</em>')
    .replace(/~~([^~]+)~~/g,'<del>$1</del>');
  // restore placeholders (a held link/code may itself contain another placeholder)
  let out=s;
  for(let pass=0;pass<4&&out.indexOf('\u0001H')>-1;pass++)
    out=out.replace(/\u0001H(\d+)\u0001/g,(m,i)=>held[+i-1]||'');
  return out;
}
/* External links in the chat / modals open in the system browser when the desktop
   bridge exists (WebView2 ignores target=_blank); a plain browser opens them itself. */
function openExternal(url){
  // 2026-12-26：WebView2 里 window.open 是 no-op；bridge 未就绪/失败不能静默。
  const isWebView=!!(window.chrome&&window.chrome.webview);
  const manual=(why)=>toast((why?why+'；':'')+'请手动在系统浏览器打开：'+url,'err');
  const invoke=(a)=>{
    let r;
    try{ r=a.open_external(url); }catch(err){ manual('无法打开链接：'+((err&&err.message)||err)); return; }
    let done=false;
    const timer=setTimeout(()=>{ if(done)return; done=true; manual('等待系统浏览器响应超时'); },5000);
    Promise.resolve(r).then(res=>{
      if(done)return; done=true; clearTimeout(timer);
      if(res&&res.ok===false) manual('无法打开链接：'+(res.error||'未知错误'));
      else toast('已请求在系统浏览器打开：'+url+'（若未弹出，请手动访问）','ok');
    }).catch(err=>{ if(done)return; done=true; clearTimeout(timer); manual('无法打开链接：'+((err&&err.message)||err)); });
  };
  const api=window.pywebview&&window.pywebview.api;
  if(api&&typeof api.open_external==='function'){ invoke(api); return true; }
  if(!isWebView) return false;  // 普通浏览器：保留 <a target=_blank> 默认行为
  let tries=0;
  const wait=setInterval(()=>{
    tries++;
    const bb=window.pywebview&&window.pywebview.api;
    if(bb&&typeof bb.open_external==='function'){ clearInterval(wait); invoke(bb); }
    else if(tries>=5){ clearInterval(wait); manual('系统浏览器桥接尚未就绪'); }
  },500);
  return true;
}
document.addEventListener('click',e=>{
  const t=e.target;
  const a=t&&t.closest?t.closest('a[href]'):null;
  if(!a) return;
  let u;
  try{ u=new URL(a.getAttribute('href'),location.href); }catch{ return; }
  if(u.protocol!=='http:'&&u.protocol!=='https:') return;
  if(openExternal(u.href)) e.preventDefault();   // desktop: system browser, never the WebView
},true);
function renderMarkdown(src){
  if(!src) return '';
  // 1) pull fenced code blocks out so their contents are never markdown-processed
  const blocks=[]; const HOLD='\u0000CB'+';';
  src = src.replace(/```([^\n`]*)\n?([\s\S]*?)(?:```|$)/g, (m,lang,code)=>{
    const i=blocks.length;
    blocks.push({lang:(lang||'').trim(), code:code.replace(/\n$/,'')});
    return HOLD+i+'\u0000';
  });
  // 2) escape everything else, then inline-markdown + block structure
  const lines = esc(src).split('\n');
  const out=[]; let list=null; let para=[];
  const flushPara=()=>{ if(para.length){ out.push('<p>'+para.join('<br>')+'</p>'); para=[]; } };
  const flushList=()=>{ if(list){ out.push('<'+list.tag+'>'+list.items.map(i=>'<li>'+i+'</li>').join('')+'</'+list.tag+'>'); list=null; } };
  for(const raw of lines){
    const line=raw;
    const cb=line.indexOf(HOLD);
    if(cb>-1){ flushPara(); flushList();
      const m=line.match(new RegExp(HOLD.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')+'(\\d+)\u0000'));
      if(m){ const b=blocks[+m[1]];
        out.push('<div class="codeblock"><div class="codebar"><span class="lang">'+
          esc(b.lang||'code')+'</span><button class="copycode" data-code="'+
          esc(b.code)+'">复制</button></div><pre><code>'+esc(b.code)+'</code></pre></div>'); }
      continue; }
    if(/^\s*$/.test(line)){ flushPara(); flushList(); continue; }
    let m;
    if((m=line.match(/^&gt;\s?(.*)$/))){ flushPara(); flushList();
      out.push('<blockquote>'+mdInline(m[1])+'</blockquote>'); continue; }
    if((m=line.match(/^\s*[-*+]\s+(.*)$/))){ flushPara();
      if(!list||list.tag!=='ul'){ flushList(); list={tag:'ul',items:[]}; }
      list.items.push(mdInline(m[1])); continue; }
    if((m=line.match(/^\s*\d+\.\s+(.*)$/))){ flushPara();
      if(!list||list.tag!=='ol'){ flushList(); list={tag:'ol',items:[]}; }
      list.items.push(mdInline(m[1])); continue; }
    if((m=line.match(/^(#{1,3})\s+(.*)$/))){ flushPara(); flushList();
      const lv=m[1].length; out.push('<h'+lv+'>'+mdInline(m[2])+'</h'+lv+'>'); continue; }
    if(/^\s*(-{3,}|\*{3,})\s*$/.test(line)){ flushPara(); flushList(); out.push('<hr>'); continue; }
    flushList(); para.push(mdInline(line));
  }
  flushPara(); flushList();
  return out.join('');
}
// wire copy buttons inside a rendered container (event delegation on log)
log.addEventListener('click', (e)=>{
  const b=e.target.closest('.copycode'); if(!b) return;
  navigator.clipboard.writeText(b.getAttribute('data-code')||'').then(()=>{
    b.textContent='已复制'; setTimeout(()=>{b.textContent='复制';},1200); });
});

/* ============================ health ============================ */
async function health(){
  try{
    const r=await fetch('/health'); const h=await r.json();
    const c=h.caps||{};
    dot.className='dot '+(h.ok?'on':'off')+(busy?' busy':'');
    meta.textContent=(h.ok?'就绪':'引擎离线')+' · '+(c.backend||'?')+' · '
      +(c.layers||'?')+'层 · ctx '+(fmtCtx(h.context_length)||'?')
      +(h.version?' · v'+h.version:'');
    engineHint.textContent = h.ok ? (c.model||'qwen4-35b-a3b') : '';
    warnBox.textContent=h.warn||'';
    if(!h.ok && !busy){ /* keep composer enabled; send will surface the error */ }
  }catch{ dot.className='dot off'; meta.textContent='服务不可达'; engineHint.textContent=''; }
}
health(); setInterval(health,15000);

/* ============================ rendering ============================ */
/* ---- persistence (localStorage; client-side only, never telemetry) ---- */
const LS_KEY='scoreh.chat.v1', LS_MAX=40;
function saveState(){
  try{ localStorage.setItem(LS_KEY, JSON.stringify(
    {messages:messages.slice(-LS_MAX), effort:effortSel.value})); }catch{}
}
function loadState(){
  try{
    const raw=localStorage.getItem(LS_KEY); if(!raw) return false;
    const st=JSON.parse(raw);
    if(!st||!Array.isArray(st.messages)||!st.messages.length) return false;
    messages=st.messages.filter(m=>m&&(m.role==='user'||m.role==='assistant')&&typeof m.content==='string');
    if(st.effort&&[...effortSel.options].some(o=>o.value===st.effort)) effortSel.value=st.effort;
    return messages.length>0;
  }catch{ return false; }
}
function clearState(){ try{ localStorage.removeItem(LS_KEY); }catch{} }
function renderHistory(){
  log.innerHTML='';
  if(!messages.length){ renderEmpty(); return; }
  for(const m of messages){
    if(m.role==='user'){ addUserMsg(m.content); continue; }
    const {m:am,bub}=msgShell('asst');
    if(m.reasoning_content){
      const det=el('details','reason');
      const sum=el('summary'); sum.innerHTML='<span class="caret">▶</span>'+
        '<span class="thinking-tag done">思考完毕</span>';
      const rb=el('div','rbody'); rb.textContent=m.reasoning_content;
      det.appendChild(sum); det.appendChild(rb); bub.appendChild(det);
    }
    const body=el('div','md');
    if(m.content) body.innerHTML=renderMarkdown(m.content||'');
    else if(m.reasoning_content) body.innerHTML='<span class="gen-hint">（仅思考，无正文）</span>';
    bub.appendChild(body); am._raw=m.content||'';
    const foot=el('div','afoot');
    foot.appendChild(el('span','spacer'));
    const copy=el('button','ibtn','⧉ 复制'); copy.type='button';
    copy.addEventListener('click',()=>{ navigator.clipboard.writeText(am._raw||'')
      .then(()=>{ copy.textContent='✓ 已复制'; copy.classList.add('copied');
        setTimeout(()=>{copy.textContent='⧉ 复制';copy.classList.remove('copied');},1300); }); });
    const regen=el('button','ibtn','↻ 重新生成'); regen.type='button';
    regen.addEventListener('click',()=>{ regenerateFrom(am); });
    foot.appendChild(copy); foot.appendChild(regen);
    bub.parentNode.appendChild(foot);
  }
  scrollBottom(true);
}
function renderEmpty(){
  log.innerHTML='';
  const w=el('div','empty');
  w.appendChild(el('div','big','ScoreH'));
  w.appendChild(el('div','sub','Qwen4-35B-A3B · 本地推理引擎。开始对话，或试试：'));
  const chips=el('div','chips');
  for(const s of SUGGESTIONS){
    const ch=el('button','chip',s); ch.type='button';
    ch.addEventListener('click',()=>{ inp.value=s; autoResize(); inp.focus(); send(); });
    chips.appendChild(ch);
  }
  w.appendChild(chips); log.appendChild(w);
}
function msgShell(role){
  const m=el('div','msg '+role);
  const who=el('div','who');
  who.appendChild(el('span','ava',role==='user'?'我':null));
  who.appendChild(el('span',null,role==='user'?'你':'ScoreH'));
  m.appendChild(who);
  const bub=el('div','bubble'); m.appendChild(bub);
  log.appendChild(m); return {m,bub};
}
function addUserMsg(text){
  const {bub}=msgShell('user'); bub.textContent=text; scrollBottom(true);
}
function asstSkeleton(){
  const {m,bub}=msgShell('asst');
  // reasoning container (collapsed; opened live while thinking)
  const det=el('details','reason'); det.style.display='none';
  const sum=el('summary'); sum.innerHTML='<span class="caret blink">▶</span>'+
    '<span class="thinking-tag">思考中…</span>';
  const rbody=el('div','rbody');
  det.appendChild(sum); det.appendChild(rbody); bub.appendChild(det);
  const body=el('div','md'); body.innerHTML='<span class="gen-hint">正在生成…</span>';
  bub.appendChild(body);
  const foot=el('div','afoot'); foot.style.display='none'; bub.parentNode.appendChild(foot);
  scrollBottom(true);
  return {m,bub,det,sum,rbody,body,foot};
}
function finalizeFoot(foot,tokS,tokens,asstNode){
  foot.style.display='flex';
  foot.innerHTML='';
  if(tokS!=null){ const s=el('span','stat'); s.innerHTML='⚡ '+tokS+' tok/s'; foot.appendChild(s); }
  if(tokens!=null){ const s=el('span','stat'); s.textContent=tokens+' tokens'; foot.appendChild(s); }
  foot.appendChild(el('span','spacer'));
  const copy=el('button','ibtn','⧉ 复制'); copy.type='button';
  copy.addEventListener('click',()=>{ navigator.clipboard.writeText(asstNode._raw||'')
    .then(()=>{ copy.textContent='✓ 已复制'; copy.classList.add('copied');
      setTimeout(()=>{copy.textContent='⧉ 复制';copy.classList.remove('copied');},1300); }); });
  const regen=el('button','ibtn','↻ 重新生成'); regen.type='button';
  regen.addEventListener('click',()=>{ regenerateFrom(asstNode); });
  foot.appendChild(copy); foot.appendChild(regen);
}

/* ============================ generation ============================ */
function setBusy(on){
  busy=on; stopped=false;
  sendBtn.classList.toggle('stop',on);
  sendBtn.title=on?'停止':'发送'; sendBtn.setAttribute('aria-label',on?'停止':'发送');
  sendBtn.textContent=on?'■':'➤';
  newChatBtn.disabled=on;
  dot.className='dot '+(dot.classList.contains('on')?'on':'off')+(on?' busy':'');
  if(on){ inp.setAttribute('readonly','readonly'); }
  else { inp.removeAttribute('readonly'); inp.focus(); }
}
async function stopGen(){
  stopped=true; if(ac) ac.abort();
  try{ await fetch('/stop',{method:'POST'}); }catch{}
}
async function runStream(){
  // messages already ends with the user turn (pushed + rendered by the caller).
  const sk=asstSkeleton(); setBusy(true);
  let acc='',reason='',tokS=null,tokens=0;
  let thinkingOpen=false, doneLabel=false;
  ac=new AbortController();
  // Flip the reasoning header from 「思考中…」to 「思考完毕」 as soon as the
  // answer body starts streaming, the stream ends, or the user stops it, and
  // collapse it so the conversation reads normally. Lives outside try{} so the
  // 停止 path in catch can close the label out too (it used to stay 「思考中…」).
  const setThinkingDone=()=>{
    sk.sum.innerHTML='<span class="caret">▶</span>'+
      '<span class="thinking-tag done">思考完毕</span>';
    sk.det.open=false;
    doneLabel=true;
  };
  try{
    const resp=await fetch('/v1/chat/completions',{
      method:'POST',headers:{'Content-Type':'application/json'},
      // repetition_penalty 1.05: greedy decoding is what this UI asks for, and a
      // model that ends a paragraph without <|im_end|> will otherwise start the
      // next one and repeat itself. Mild enough not to change phrasing.
      // max_tokens 1536, not 8192: the CUDA-graph decode is gated on
      // len(prompt)+max_new <= idx_top_k (2048), so asking for 8192 silently
      // dropped the whole chat to the eager path (measured 50 tok/s vs 134).
      body:JSON.stringify({ messages:messages, max_tokens:1536, temperature:0.0,
        repetition_penalty:1.05,
        stream:true, reasoning_effort:effortSel.value }),
      signal:ac.signal });
    if(!resp.ok){ let msg='HTTP '+resp.status;
      try{ const j=await resp.json(); if(j.error&&j.error.message) msg=j.error.message; }catch{}
      throw new Error(msg); }
    const reader=resp.body.getReader(); const dec=new TextDecoder(); let buf='';
    const paint=()=>{
      if(reason){ sk.det.style.display='';
        if(!thinkingOpen && !acc){ sk.det.open=true; thinkingOpen=true; }
        sk.rbody.textContent=reason; }
      if(acc){ sk.body.innerHTML=renderMarkdown(acc)+'<span class="caret"></span>';
        if(!doneLabel) setThinkingDone(); }
      scrollBottom();
    };
    while(true){
      const {done,value}=await reader.read(); if(done) break;
      buf+=dec.decode(value,{stream:true});
      const parts=buf.split('\n'); buf=parts.pop();
      for(const line of parts){
        if(!line.startsWith('data: ')) continue;
        const payload=line.slice(6).trim();
        if(payload==='[DONE]') continue;
        let ch; try{ ch=JSON.parse(payload); }catch{ continue; }
        if(ch.error){ throw new Error(ch.error.message||'stream error'); }
        const d=ch.choices&&ch.choices[0]&&ch.choices[0].delta;
        if(d){ if(d.content) acc+=d.content; if(d.reasoning_content) reason+=d.reasoning_content; }
        if(ch.tok_s!=null) tokS=ch.tok_s;
        if(ch.usage&&ch.usage.completion_tokens!=null) tokens=ch.usage.completion_tokens;
        paint();
      }
    }
    if(acc){ sk.body.innerHTML=renderMarkdown(acc); }
    else if(reason){ sk.body.innerHTML='<span class="gen-hint">（仅思考，无正文）</span>'; }
    else { sk.body.textContent=stopped?'（已停止）':'（空响应）'; }
    if(sk.det.style.display==='none'&&reason){ sk.det.style.display=''; }
    if(reason && !doneLabel){ setThinkingDone(); }   // reasoning-only turn
    const amsg={role:'assistant',content:acc};
    if(reason) amsg.reasoning_content=reason;
    messages.push(amsg);
    sk.m._raw=acc;
    finalizeFoot(sk.foot,tokS,tokens,sk.m);
    saveState();
    scrollBottom(true);
  }catch(e){
    if(stopped||e.name==='AbortError'){
      // 停止 mid-turn: the reasoning stays in its own block and is never copied into
      // the body; close the thinking label out as 思考完毕 and put only the answer
      // text (or the stopped hint) in 正文. The saved message's content is the answer
      // text only (was: reasoning promoted to content, so a reload showed it as 正文).
      if(reason && !doneLabel) setThinkingDone();
      sk.body.textContent=acc?acc+'\n（已停止）':'（已停止）';
      if(acc||reason){
        const amsg={role:'assistant',content:acc};
        if(reason) amsg.reasoning_content=reason;
        messages.push(amsg); sk.m._raw=acc; saveState();
      }
    }else{
      sk.m.remove();   // roll back the failed turn; messages still ends at the user turn
      errBox.innerHTML='请求失败：'+esc(e.message)+' <span class="retry" id="retryBtn">重试</span>';
      const rb=document.getElementById('retryBtn');
      if(rb) rb.addEventListener('click',()=>{ errBox.innerHTML=''; runStream(); });
    }
    scrollBottom(true);
  }finally{
    setBusy(false); ac=null;
  }
}
function send(){
  const text=inp.value.trim();
  if(busy){ stopGen(); return; }
  if(accountOpen||batchOpen) return;   // a modal owns the keyboard; never send chat from it
  if(!text) return;
  errBox.innerHTML='';
  const empty=log.querySelector('.empty'); if(empty) empty.remove();
  messages.push({role:'user',content:text});
  addUserMsg(text);
  inp.value=''; autoResize();
  saveState();
  runStream();
}
function regenerateFrom(asstEl){
  if(busy||!asstEl) return;
  const assts=[...log.querySelectorAll('.msg.asst')];
  const ai=assts.indexOf(asstEl); if(ai<0) return;
  let seen=-1, cut=-1;
  for(let i=0;i<messages.length;i++){
    if(messages[i].role==='assistant'){ seen++; if(seen===ai){ cut=i; break; } }
  }
  if(cut<0) return;
  messages=messages.slice(0,cut);   // drop this assistant + every turn after it…
  let node=asstEl;                   // …and the matching DOM tail
  while(node){ const nx=node.nextElementSibling; node.remove(); node=nx; }
  errBox.innerHTML='';
  runStream();
}
function newChat(){
  if(busy) stopGen();
  messages=[]; clearState(); renderEmpty(); errBox.innerHTML=''; inp.focus();
}

/* ============================ composer ============================ */
function autoResize(){ inp.style.height='auto';
  inp.style.height=Math.min(inp.scrollHeight,200)+'px'; }
inp.addEventListener('input',autoResize);
inp.addEventListener('keydown',e=>{
  if(e.key==='Enter'&&!e.shiftKey){ e.preventDefault(); if(!busy) send(); }
});
sendBtn.addEventListener('click',()=>{ if(busy) stopGen(); else send(); });
newChatBtn.addEventListener('click',newChat);

/* ============================ more menu ============================ */
function goControlPage(){
  if(window.pywebview&&window.pywebview.api&&window.pywebview.api.go_back)
    window.pywebview.api.go_back();
  else alert('「设置」在 ScoreH 桌面窗口内可返回控制台；浏览器模式请关闭本标签页。');
}
const MORE_OPTS=[
  {icon:'👤',label:'GX 账号 / 注册',labelId:'moreAccountLbl',action:()=>openAccountModal()},
  {icon:'🗂',label:'批量任务',action:batchEntry},
  {sep:true},
  {icon:'⚙',label:'设置',action:goControlPage},
  {icon:'🧹',label:'清空对话',action:()=>{ if(!busy){ newChat(); } }},
  {icon:'⏏',label:'卸载模型',dange:true,action:async()=>{
    if(busy) stopGen();
    if(!confirm('卸载模型将释放显存并停止服务，确定？')) return;
    try{ await fetch('/shutdown',{method:'POST'}); }catch{}
    dot.className='dot off'; meta.textContent='已卸载 · 服务已停止';
    // don't strand the user: desktop -> back to the control panel; browser -> hint
    if(window.pywebview&&window.pywebview.api&&window.pywebview.api.go_back)
      setTimeout(()=>window.pywebview.api.go_back(),600);
    else errBox.innerHTML='服务已停止。可关闭本标签页，或重新启动服务后再打开。'; }},
];
(function(){
  const btn=document.getElementById('moreBtn'), menu=document.getElementById('moreMenu');
  const close=()=>menu.classList.remove('open');
  for(const it of MORE_OPTS){
    if(it.sep){ menu.appendChild(el('div','moreSep')); continue; }
    const row=el('div','moreItem'+(it.dange?' dange':'')); row.setAttribute('role','menuitem');
    row.appendChild(el('span','mico',it.icon));
    const lbl=el('span',null,it.label); if(it.labelId) lbl.id=it.labelId;
    row.appendChild(lbl);
    row.addEventListener('click',e=>{ e.stopPropagation(); close(); it.action(); });
    menu.appendChild(row);
  }
  btn.addEventListener('click',e=>{ e.stopPropagation(); menu.classList.toggle('open'); });
  document.addEventListener('click',e=>{ if(!menu.contains(e.target)) close(); });
  document.addEventListener('keydown',e=>{ if(e.key==='Escape') close(); });
})();

/* ============================ GX account ============================ */
const DESKTOP_MSG='GX 账号与批量任务请在 ScoreH 桌面窗口中使用。';
const accountBtn=document.getElementById('accountBtn');
const acctAva=document.getElementById('acctAva');
const acctName=document.getElementById('acctName');
const accountModal=document.getElementById('accountModal');
const acctClose=document.getElementById('acctClose');
const acctNoticeBox=document.getElementById('acctNotice');
const accountOut=document.getElementById('accountOut');
const accountIn=document.getElementById('accountIn');
const tabLogin=document.getElementById('tabLogin');
const tabRegister=document.getElementById('tabRegister');
const loginForm=document.getElementById('loginForm');
const registerForm=document.getElementById('registerForm');
const loginUser=document.getElementById('loginUser');
const loginPass=document.getElementById('loginPass');
const loginCode=document.getElementById('loginCode');
const loginError=document.getElementById('loginError');
const loginSubmit=document.getElementById('loginSubmit');
const linkCode=document.getElementById('linkCode');
const linkError=document.getElementById('linkError');
const linkSubmit=document.getElementById('linkSubmit');
const toRegister=document.getElementById('toRegister');
const toLogin=document.getElementById('toLogin');
const regUser=document.getElementById('regUser');
const regEmail=document.getElementById('regEmail');
const regPass=document.getElementById('regPass');
const regPass2=document.getElementById('regPass2');
const regInvite=document.getElementById('regInvite');
const regTerms=document.getElementById('regTerms');
const regPrivacy=document.getElementById('regPrivacy');
const regContent=document.getElementById('regContent');
const regError=document.getElementById('regError');
const regSubmit=document.getElementById('regSubmit');
const acctBigAva=document.getElementById('acctBigAva');
const acctUserName=document.getElementById('acctUserName');
const acctUserSub=document.getElementById('acctUserSub');
const acctOnline=document.getElementById('acctOnline');
const acctFacts=document.getElementById('acctFacts');
const acctBatch=document.getElementById('acctBatch');
const acctRefresh=document.getElementById('acctRefresh');
const acctLogout=document.getElementById('acctLogout');
const toastEl=document.getElementById('toast');

/* All account state is in memory only: no tokens/passwords touch localStorage,
   and the only network I/O is the explicit desktop bridge calls below. */
const acct={loaded:false,connected:false,online:false,user:null,cor:null,beta_free:false,error:'',updated_at:null};
let accountOpen=false, authBusy=false, accountRefreshing=false, acctView='login', acctNotice=null;
let loginAttemptSeq=0;
let wantBatchAfterLogin=false;
let toastTimer=null;

function bridgeApi(){ return (window.pywebview&&window.pywebview.api)||null; }
function hasBridge(name){ const a=bridgeApi(); return !!(a&&typeof a[name]==='function'); }
function bridgeMissingMsg(){
  return bridgeApi() ? '当前 ScoreH 桌面版本不支持该操作，请更新后重试。' : DESKTOP_MSG;
}
async function callBridge(name,payload){
  const a=bridgeApi();
  if(!a||typeof a[name]!=='function'){ const e=new Error(bridgeMissingMsg()); e.noBridge=true; throw e; }
  const res=payload===undefined ? await a[name]() : await a[name](payload);
  if(!res||typeof res!=='object') throw new Error('ScoreH 桌面桥返回了无法识别的结果。');
  return res;
}
function toast(text,kind){
  if(!text) return;
  toastEl.textContent=String(text);
  toastEl.className='show'+(kind?' '+kind:'');
  if(toastTimer) clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>{ toastEl.className=''; },3000);
}
function firstChar(name){ const cs=[...String(name||'')]; return (cs[0]||'G').toUpperCase(); }
function plainValue(v){
  if(v==null) return '';
  if(typeof v==='string'||typeof v==='number') return String(v);
  if(typeof v==='object'){
    for(const k of ['name','title','label','id']) if(v[k]!=null&&typeof v[k]!=='object') return String(v[k]);
  }
  return '';
}
function fmtWhen(v){
  if(v==null||v===''||v===0) return '';
  const d=new Date(typeof v==='number'&&v<1e12?v*1000:v);
  if(isNaN(d.getTime())) return String(v);
  return d.toLocaleString('zh-CN',{hour12:false});
}

function showAcctNotice(text,kind,source){
  acctNotice=text?{text:String(text),kind:kind||'info',source:source||'auth'}:null;
  acctNoticeBox.textContent=acctNotice?acctNotice.text:'';
  acctNoticeBox.className='acct-notice'+(acctNotice?' '+acctNotice.kind:'');
  acctNoticeBox.hidden=!acctNotice;
}
function setAcctTab(tab,keepNotice){
  acctView=tab==='register'?'register':'login';
  const isLogin=acctView==='login';
  tabLogin.classList.toggle('on',isLogin); tabRegister.classList.toggle('on',!isLogin);
  tabLogin.setAttribute('aria-selected',isLogin?'true':'false');
  tabRegister.setAttribute('aria-selected',isLogin?'false':'true');
  loginForm.hidden=!isLogin; registerForm.hidden=isLogin;
  loginPass.value=''; loginCode.value=''; linkCode.value=''; regPass.value=''; regPass2.value='';
  loginError.textContent=''; linkError.textContent=''; regError.textContent='';
  if(!keepNotice) showAcctNotice(null);
}
function refreshMoreLabels(){
  const lbl=document.getElementById('moreAccountLbl');
  if(lbl) lbl.textContent=acct.connected?('GX 账号 · '+String((acct.user||{}).username||'已登录')):'GX 账号 / 注册';
}
function refreshAccountUI(){
  const name=acct.connected?String((acct.user||{}).username||'GX 用户'):'';
  if(acct.connected){
    acctAva.textContent=firstChar(name); acctAva.classList.add('on');
    acctName.textContent=name; acctName.title=name;
    accountBtn.classList.add('signed'); accountBtn.title='GX 账号：'+name+'（点击查看账号与批量任务）';
  }else{
    acctAva.textContent='G'; acctAva.classList.remove('on');
    acctName.textContent='登录 / 注册'; acctName.title='';
    accountBtn.classList.remove('signed'); accountBtn.title='GX 账号：登录 / 注册';
  }
  refreshMoreLabels();
  if(accountOpen) renderAccountView();
}
function applyAccountStatus(s){
  if(!s||typeof s!=='object') return false;
  acct.loaded=true;
  if(s.ok===false&&typeof s.connected!=='boolean'){ acct.error=String(s.error||'账号状态不可用'); return false; }
  if(s.connected){
    acct.connected=true; acct.online=!!s.online;
    acct.user=(s.user&&typeof s.user==='object')?s.user:{};
    acct.cor=(s.cor&&typeof s.cor==='object')?s.cor:null;
    acct.beta_free=!!s.beta_free;
    acct.error=''; acct.updated_at=s.updated_at==null?null:s.updated_at;
  }else{
    acct.connected=false; acct.online=false; acct.user=null; acct.cor=null; acct.beta_free=false;
    acct.error=String(s.error||''); acct.updated_at=s.updated_at==null?null:s.updated_at;
  }
  refreshAccountUI();
  return acct.connected;
}
function renderAccountIn(){
  const u=acct.user||{};
  const name=String(u.username||'GX 用户');
  acctBigAva.textContent=firstChar(name);
  acctUserName.textContent=name; acctUserName.title=name;
  const group=plainValue(u.group);
  acctUserSub.textContent=group||'GX 用户';
  acctOnline.textContent=acct.online?'在线':'离线';
  acctOnline.className='acct-pill '+(acct.online?'on':'off');
  acctFacts.textContent='';
  const addFact=(k,v)=>{ const row=el('div','acct-fact');
    row.appendChild(el('span','k',k)); row.appendChild(el('span','v',v)); acctFacts.appendChild(row); };
  addFact('用户组',group||'—');
  const cor=acct.cor||{};
  const unit=plainValue(cor.unit)||'Cor';
  addFact('Cor 余额',cor.balance==null?'—':(String(cor.balance)+' '+unit));
  if(cor.lifetime_used!=null) addFact('Cor 累计使用',String(cor.lifetime_used)+' '+unit);
  addFact('账号 ID',plainValue(u.id)||'—');
  if(acct.beta_free) addFact('测试期权益','免费');
  const when=fmtWhen(acct.updated_at);
  if(when) addFact('状态更新',when);
}
function renderAccountView(){
  if(!accountOpen) return;
  accountOut.hidden=acct.connected;
  accountIn.hidden=!acct.connected;
  if(acct.connected){ renderAccountIn(); return; }
  if(!hasBridge('account_status')) showAcctNotice(bridgeMissingMsg(),'warn','gate');
}
function focusAccountFirst(){
  if(!accountOpen) return;
  if(acct.connected){ acctBatch.focus(); return; }
  if(acctView==='register') regUser.focus(); else loginUser.focus();
}
function openAccountModal(tab,notice){
  if(batchOpen) closeBatchModal(false);
  accountOpen=true;
  if(tab==='register'||tab==='login') acctView=tab;
  setAcctTab(acctView,true);
  showAcctNotice(null);
  accountModal.classList.add('open');
  accountModal.setAttribute('aria-hidden','false');
  accountBtn.setAttribute('aria-expanded','true');
  renderAccountView();
  if(notice) showAcctNotice(notice.text,notice.kind,notice.source);
  if(hasBridge('account_status')){
    if(!acct.loaded&&!notice) showAcctNotice('正在读取 GX 账号状态…','info','status');
    accountRefresh(false);
  }
  focusAccountFirst();
}
function closeAccountModal(restoreFocus){
  if(!accountOpen) return;
  accountOpen=false;
  accountModal.classList.remove('open');
  accountModal.setAttribute('aria-hidden','true');
  accountBtn.setAttribute('aria-expanded','false');
  loginPass.value=''; loginCode.value=''; regPass.value=''; regPass2.value='';
  loginError.textContent=''; regError.textContent='';
  showAcctNotice(null);
  wantBatchAfterLogin=false;
  if(restoreFocus!==false) accountBtn.focus();
}
async function accountRefresh(quiet){
  if(accountRefreshing||!hasBridge('account_status')) return null;
  accountRefreshing=true;
  try{
    const res=await callBridge('account_status');
    applyAccountStatus(res);
    if(accountOpen){
      if(acctNotice&&acctNotice.source==='status') showAcctNotice(null);
      if(acct.connected&&acctNotice&&acctNotice.source==='gate') showAcctNotice(null);
      if(acct.loaded&&acct.error) showAcctNotice('账号状态：'+acct.error,'warn','status');
      if(acct.loaded) renderAccountView();
    }
    return res;
  }catch(err){
    const m=(err&&err.message)||String(err);
    acct.loaded=true; acct.error=m;
    if(accountOpen){
      if(acctNotice&&acctNotice.source==='status') showAcctNotice(null);
      showAcctNotice('账号状态获取失败：'+m,'warn','status');
      renderAccountView();
    }else if(!quiet) toast('账号状态获取失败：'+m,'err');
    return null;
  }finally{
    accountRefreshing=false;
  }
}
async function refreshAccountFromButton(){
  if(accountRefreshing||authBusy) return;
  acctRefresh.disabled=true; acctRefresh.textContent='刷新中…';
  try{ await accountRefresh(false); }
  finally{ acctRefresh.disabled=false; acctRefresh.textContent='刷新状态'; }
}
function setAuthBusy(on,which){
  authBusy=on;
  loginSubmit.disabled=on; regSubmit.disabled=on;
  linkSubmit.disabled=on;
  loginSubmit.textContent=(on&&which==='login')?'登录中…':'登录';
  regSubmit.textContent=(on&&which==='register')?'创建中…':'创建账号';
}
function afterLogin(){
  if(wantBatchAfterLogin&&acct.connected){
    wantBatchAfterLogin=false;
    if(accountOpen) closeAccountModal(false);
    openBatchModal();
    return;
  }
  if(accountOpen) renderAccountView();
}
// 2026-12-26：登录失败按类别给出如实、可操作的提示；不把网络/服务故障说成密码错。
function loginFailureText(res, fallback){
  const kind=String((res&&res.kind)||'');
  const hints={
    bad_credentials:'请检查用户名/邮箱和密码后重新输入。',
    bad_username:'请检查用户名/邮箱后重新输入。',
    bad_password:'请重新输入密码后重试。',
    network:'请检查网络连接（或稍后）重试；已保留你输入的账号与密码。',
    rate_limited:'请稍等片刻后重试；已保留你输入的内容。',
    server:'GX星云服务器暂时不可用，请稍后重试；已保留你输入的内容。',
    timeout:'登录请求超时：请检查网络连接后重试；已保留你输入的内容。',
    two_factor:'请重新输入两步验证码后重试。',
    email_unverified:'请先查收验证邮件并完成验证后再登录。',
    account_restricted:'该账号已被限制登录，请联系 GX星云管理员。',
    local_storage:'请检查本机账号目录的写入权限后重试。',
    invalid_input:'请检查用户名/邮箱与密码的填写后重试。'
  };
  let msg=String((res&&res.error)||fallback||'登录未完成，请稍后重试。').trim();
  const h=hints[kind]||'请检查输入或网络后重试。';
  if(!/重新输入|重试|重新登录|检查/.test(msg)) msg+=' '+h;
  return msg;
}
async function submitLogin(){
  if(authBusy) return;
  loginError.textContent='';
  const login=loginUser.value.trim(), password=loginPass.value, code=loginCode.value.trim();
  if(!login){ loginError.textContent='请输入 GX 账号或邮箱。'; loginUser.focus(); return; }
  if(!password){ loginError.textContent='请输入密码。'; loginPass.focus(); return; }
  if(!hasBridge('account_login')){ const m=bridgeMissingMsg(); loginError.textContent=m; toast(m,'err'); return; }
  const attempt=++loginAttemptSeq;
  const timeoutMs=Math.max(100,Number(window.__loginTimeoutMs)||25000);
  setAuthBusy(true,'login');
  let res=null, err=null, timedOut=false;
  try{
    res=await Promise.race([
      callBridge('account_login',{login:login,password:password,code:code}),
      new Promise((_,reject)=>setTimeout(()=>{ timedOut=true; reject({__loginTimeout:true}); },timeoutMs)),
    ]);
  }catch(e){
    if(timedOut||(e&&e.__loginTimeout)){
      err={message:'登录请求超时（'+Math.round(timeoutMs/1000)+' 秒）：请检查网络连接后重试；已保留你输入的内容。',kind:'timeout'};
    }else{ err=e; }
  }finally{
    setAuthBusy(false,'');
  }
  if(attempt!==loginAttemptSeq) return;
  if(err){
    // 异常（桥不可用/超时/网络）也算失败：保留账号与密码，允许直接修改后重试。
    let m=String((err&&err.message)||err||'登录失败，请稍后重试。').trim();
    if(!/重新输入|重试|重新登录|检查/.test(m)) m+=' 请检查网络连接后重试；已保留你输入的内容。';
    loginError.textContent=m;
    loginPass.focus();
    return;
  }
  if(!res||typeof res!=='object'){ loginError.textContent='账号服务返回了无效数据，请稍后重试。'; return; }
  if(res.ok===false||res.connected!==true){
    const kind=String(res.kind||'');
    const msg=loginFailureText(res, res.need_2fa?'需要两步验证码。':'登录失败，请检查账号或密码。');
    loginError.textContent=msg;
    // 失败不关窗、不禁用输入：2FA 保留密码只清验证码；凭据错误保留账号并选中密码；
    // 网络/服务/限流保留账号与密码，用户可直接重试或修改后重新登录。
    if(res.need_2fa||kind==='two_factor'){ loginCode.value=''; loginCode.focus(); }
    else if(kind==='bad_username'){ loginUser.focus(); loginUser.select(); }
    else if(kind==='bad_password'||kind==='bad_credentials'||kind==='invalid_input'){ loginPass.focus(); loginPass.select(); }
    else { loginPass.focus(); }
    return;
  }
  loginPass.value=''; loginCode.value='';
  applyAccountStatus(res);
  showAcctNotice(null);
  toast('已登录 GX 账号。','ok');
  afterLogin();
}
async function submitLink(){
  if(authBusy) return;
  linkError.textContent='';
  const code=linkCode.value.trim();
  if(!code){ linkError.textContent='请输入凌美核心生成的关联码。'; linkCode.focus(); return; }
  if(!hasBridge('account_link')){ const m=bridgeMissingMsg(); linkError.textContent=m; toast(m,'err'); return; }
  setAuthBusy(true,'link');
  try{
    const res=await callBridge('account_link',{code:code});
    if(res.ok===false||res.connected!==true){
      linkError.textContent=String(res.error||'关联失败：关联码可能已过期或已使用，请在凌美核心重新生成。');
      return;
    }
    linkCode.value='';
    applyAccountStatus(res);
    showAcctNotice(null);
    toast('已通过凌美核心关联并登录 GX 账号。','ok');
    afterLogin();
  }catch(err){
    linkCode.value='';
    const m=(err&&err.message)||String(err);
    linkError.textContent=m;
    if(err&&err.noBridge) toast(m,'err');
  }finally{
    setAuthBusy(false,'');
  }
}
async function submitRegister(){
  if(authBusy) return;
  regError.textContent='';
  const username=regUser.value.trim(), email=regEmail.value.trim();
  const password=regPass.value, passwordConfirm=regPass2.value, invite=regInvite.value.trim();
  const nameLen=[...username].length;
  if(nameLen<2||nameLen>20){ regError.textContent='用户名需为 2–20 个字符。'; regUser.focus(); return; }
  if(!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)){ regError.textContent='请输入有效的邮箱地址。'; regEmail.focus(); return; }
  if([...password].length<8||!/[A-Za-z]/.test(password)||!/\d/.test(password)){
    regError.textContent='密码至少 8 位，且需同时包含字母和数字。'; regPass.focus(); return; }
  if(password!==passwordConfirm){ regError.textContent='两次输入的密码不一致。'; regPass2.focus(); return; }
  if(!regTerms.checked||!regPrivacy.checked||!regContent.checked){
    regError.textContent='请先阅读并同意全部三项协议（用户协议、隐私政策、内容规范）。';
    (!regTerms.checked?regTerms:!regPrivacy.checked?regPrivacy:regContent).focus();
    return;
  }
  if(!hasBridge('account_register')){ const m=bridgeMissingMsg(); regError.textContent=m; toast(m,'err'); return; }
  setAuthBusy(true,'register');
  try{
    const res=await callBridge('account_register',{username:username,email:email,password:password,
      password_confirm:passwordConfirm,agree_terms:true,agree_privacy:true,agree_content:true,invite:invite});
    regPass.value=''; regPass2.value='';
    if(res.ok!==true||res.registered===false){
      regError.textContent=String(res.error||'注册失败，请稍后重试。'); regPass.focus(); return;
    }
    const uname=String(res.username||username);
    let message=String(res.message||'注册成功。');
    if(res.needs_verify&&!/验证/.test(message)) message+=' 请查收验证邮件完成验证后再登录。';
    if(res.logged_in){
      // The bridge's register() already logged in and returns the full status in
      // `account`; use it directly so auto-login needs no extra GX星云 round trip.
      const account=(res.account&&typeof res.account==='object')?res.account:null;
      if(account&&account.connected===true&&account.user){
        applyAccountStatus(account);
      }else{
        let st=null;
        try{ st=await callBridge('account_status'); }catch{}
        if(st&&st.connected) applyAccountStatus(st);
        else applyAccountStatus({ok:true,connected:true,online:true,
          user:(account&&account.user)||account||{username:uname},
          cor:(account&&account.cor)||null,beta_free:!!(account&&account.beta_free),
          updated_at:(account&&account.updated_at)||null});
      }
      showAcctNotice(null);
      toast(message,'ok');
      afterLogin();
      return;
    }
    setAcctTab('login',true);
    loginUser.value=uname;
    loginError.textContent='';
    showAcctNotice(message,'ok','auth');
    loginPass.focus();
  }catch(err){
    regPass.value=''; regPass2.value='';
    const m=(err&&err.message)||String(err);
    regError.textContent=m;
    if(err&&err.noBridge) toast(m,'err');
  }finally{
    setAuthBusy(false,'');
  }
}
async function doLogout(){
  if(authBusy) return;
  if(!hasBridge('account_logout')){ const m=bridgeMissingMsg(); showAcctNotice(m,'warn','gate'); toast(m,'err'); return; }
  authBusy=true; acctLogout.disabled=true; acctLogout.textContent='退出中…';
  try{
    const res=await callBridge('account_logout');
    if(res.ok===false){
      showAcctNotice('退出登录未完成：'+String(res.warning||res.error||'本地凭据清除失败，请重试。'),'err','auth');
      return;
    }
    const warning=res.warning?String(res.warning):'';
    acct.loaded=true; acct.connected=false; acct.online=false; acct.user=null; acct.cor=null;
    acct.beta_free=false; acct.error=''; acct.updated_at=null;
    resetBatchLocal(true);
    refreshAccountUI();
    setAcctTab('login',true);
    loginUser.value='';
    showAcctNotice(warning?('已退出登录。'+warning):'已退出登录。','ok','auth');
    toast('已退出 GX 账号。','ok');
    focusAccountFirst();
  }catch(err){
    showAcctNotice('退出登录失败：'+((err&&err.message)||String(err)),'err','auth');
  }finally{
    authBusy=false; acctLogout.disabled=false; acctLogout.textContent='退出登录';
  }
}
window.addEventListener('pywebviewready',()=>{ if(!acct.loaded) accountRefresh(true); });
accountBtn.addEventListener('click',()=>openAccountModal());
acctClose.addEventListener('click',()=>closeAccountModal());
accountModal.addEventListener('click',e=>{ if(e.target===accountModal) closeAccountModal(); });
tabLogin.addEventListener('click',()=>setAcctTab('login'));
tabRegister.addEventListener('click',()=>setAcctTab('register'));
toRegister.addEventListener('click',()=>{ setAcctTab('register'); regUser.focus(); });
toLogin.addEventListener('click',()=>{ setAcctTab('login'); loginUser.focus(); });
loginForm.addEventListener('submit',e=>{ e.preventDefault(); submitLogin(); });
linkSubmit.addEventListener('click',()=>{ submitLink(); });
registerForm.addEventListener('submit',e=>{ e.preventDefault(); submitRegister(); });
acctBatch.addEventListener('click',()=>{ if(acct.connected) openBatchModal(); });
acctRefresh.addEventListener('click',refreshAccountFromButton);
acctLogout.addEventListener('click',doLogout);

/* ============================ batch queue ============================ */
const batchModal=document.getElementById('batchModal');
const batchTitle=document.getElementById('batchTitle');
const batchClose=document.getElementById('batchClose');
const batchClose2=document.getElementById('batchClose2');
const batchFiles=document.getElementById('batchFiles');
const batchPrompt=document.getElementById('batchPrompt');
const batchAdd=document.getElementById('batchAdd');
const batchPending=document.getElementById('batchPending');
const batchCount=document.getElementById('batchCount');
const batchEffort=document.getElementById('batchEffort');
const batchMaxTokens=document.getElementById('batchMaxTokens');
const batchTemp=document.getElementById('batchTemp');
const batchStart=document.getElementById('batchStart');
const batchCancel=document.getElementById('batchCancel');
const batchRefresh=document.getElementById('batchRefresh');
const batchFolder=document.getElementById('batchFolder');
const batchMsg=document.getElementById('batchMsg');
const batchStatus=document.getElementById('batchStatus');

const BATCH_MAX_ITEMS=20, BATCH_MAX_CHARS=200000;
const BATCH_MAX_NAME_CHARS=80;   // mirrors batch_queue._MAX_NAME_CHARS (start would reject longer names)
const BATCH_STATE_TEXT={queued:'排队中',pending:'排队中',running:'运行中',done:'已完成',error:'失败',failed:'失败',cancelled:'已取消',canceled:'已取消'};
const BATCH_STATE_CLASS={queued:'queued',pending:'queued',running:'running',done:'done',error:'error',failed:'error',cancelled:'cancelled',canceled:'cancelled'};
function freshBatchState(){ return {loaded:false,running:false,cancelling:false,jobs:[],counts:null,output_dir:'',username:'',error:''}; }
let pendingTasks=[], pasteSeq=0;
let batchOpen=false, batchStarting=false, batchPollBusy=false, batchPollTimer=null, batchSig='', batchStatusError='';
let batchState=freshBatchState();

function setBatchMsg(text,kind){
  batchMsg.textContent=text?String(text):'';
  batchMsg.className='batch-msg'+(text&&kind?' '+kind:'');
}
function stopBatchPoll(){ if(batchPollTimer){ clearTimeout(batchPollTimer); batchPollTimer=null; } }
function scheduleBatchPoll(delay){
  stopBatchPoll();
  if(!batchOpen) return;
  batchPollTimer=setTimeout(()=>{ batchPollTimer=null; pollBatchOnce(); },delay);
}
function updateBatchButtons(){
  const full=pendingTasks.length>=BATCH_MAX_ITEMS;
  batchAdd.disabled=full||batchStarting||!hasBridge('batch_start');
  batchFiles.disabled=full;
  // The queue accepts new items while a run is active (they are appended), so only
  // "no pending" / "starting" block the button; cancel stays available until cancelling.
  batchStart.disabled=pendingTasks.length===0||batchStarting||!hasBridge('batch_start');
  batchCancel.disabled=!batchState.running||batchState.cancelling||batchStarting||!hasBridge('batch_cancel');
  batchRefresh.disabled=!hasBridge('batch_status');
  batchFolder.disabled=!hasBridge('batch_open_folder');
}
function refreshPending(){
  batchCount.textContent=pendingTasks.length+' / '+BATCH_MAX_ITEMS;
  batchCount.classList.toggle('full',pendingTasks.length>=BATCH_MAX_ITEMS);
  batchPending.textContent='';
  if(!pendingTasks.length){
    batchPending.appendChild(el('div','batch-empty','还没有待办任务。选择 .txt / .md 文件，或粘贴一条提示词后点「加入待办」。'));
  }else{
    pendingTasks.forEach((t,i)=>{
      const row=el('div','bp-row');
      const top=el('div','bp-top');
      top.appendChild(el('span','bp-name',t.name));
      top.appendChild(el('span','bp-meta',[...t.prompt].length+' 字符'));
      const del=el('button','bp-del','移除'); del.type='button';
      del.setAttribute('aria-label','移除待办 '+t.name);
      del.addEventListener('click',()=>{ pendingTasks.splice(i,1); refreshPending(); });
      top.appendChild(del); row.appendChild(top);
      const flat=t.prompt.replace(/\s+/g,' ').trim(), cs=[...flat];
      if(cs.length) row.appendChild(el('div','bp-prev',cs.slice(0,60).join('')+(cs.length>60?'…':'')));
      batchPending.appendChild(row);
    });
  }
  updateBatchButtons();
}
function batchClipName(name){
  const cs=[...String(name||'').trim()];
  if(cs.length<=BATCH_MAX_NAME_CHARS) return cs.join('');
  return cs.slice(0,BATCH_MAX_NAME_CHARS-1).join('')+'…';
}
function batchJobRow(j){
  const raw=String(j.state||'');
  const cls=BATCH_STATE_CLASS[raw]||'queued';
  const row=el('div','bj-row');
  const line=el('div','bj-line');
  line.appendChild(el('span','bj-state '+cls,BATCH_STATE_TEXT[raw]||raw||'未知'));
  line.appendChild(el('span','bj-name',String(j.name||'未命名任务')));
  const dur=Number(j.duration_s), tk=Number(j.tokens), ts=Number(j.tok_s);
  if(j.duration_s!=null&&Number.isFinite(dur)) line.appendChild(el('span','bj-meta','耗时 '+dur.toFixed(1)+'s'));
  if(j.tokens!=null&&Number.isFinite(tk)) line.appendChild(el('span','bj-meta',tk+' tokens'));
  if(j.tok_s!=null&&Number.isFinite(ts)) line.appendChild(el('span','bj-meta',ts.toFixed(1)+' tok/s'));
  row.appendChild(line);
  if(j.prompt_preview) row.appendChild(el('div','bj-prev',String(j.prompt_preview)));
  // Cancelled rows carry a human reason in `error` ("已取消" / account switch),
  // but they are not failures: don't render them with the red "错误：" prefix.
  if(j.error&&!['cancelled','canceled'].includes(String(j.state||''))) row.appendChild(el('div','bj-err','错误：'+String(j.error)));
  else if(j.error&&String(j.error)!=='已取消') row.appendChild(el('div','bj-err','取消原因：'+String(j.error)));
  if(j.output_path) row.appendChild(el('div','bj-path','输出：'+String(j.output_path)));
  return row;
}
function batchCountsOf(s,jobs){
  const base={total:jobs.length,queued:0,running:0,done:0,error:0,cancelled:0};
  for(const j of jobs){
    const st=String((j&&j.state)||'');
    if(st==='queued'||st==='pending') base.queued++;
    else if(st==='running') base.running++;
    else if(st==='done') base.done++;
    else if(st==='error'||st==='failed') base.error++;
    else if(st==='cancelled'||st==='canceled') base.cancelled++;
  }
  if(!s.counts||typeof s.counts!=='object') return base;
  const out={};
  for(const k of ['total','queued','running','done','error','cancelled']){
    const n=Number(s.counts[k]);
    out[k]=Number.isFinite(n)?n:base[k];
  }
  return out;
}
function renderBatchStatus(force){
  if(!batchOpen) return;
  const s=batchState;
  const sig=JSON.stringify([s.loaded,s.running,s.cancelling,s.jobs,s.counts,s.output_dir,s.error,batchStatusError]);
  if(!force&&sig===batchSig) return;
  batchSig=sig;
  batchStatus.textContent='';
  if(batchStatusError) batchStatus.appendChild(el('div','bs-err','状态获取失败：'+batchStatusError));
  if(!s.loaded){
    if(!batchStatusError) batchStatus.appendChild(el('div','bs-empty','正在获取队列状态…'));
    return;
  }
  const jobs=Array.isArray(s.jobs)?s.jobs:[];
  const c=batchCountsOf(s,jobs);
  batchStatus.appendChild(el('div','bs-counts',
    '记录 '+c.total+'（含历史）· 排队 '+c.queued+' · 运行 '+c.running+' · 完成 '+c.done+' · 失败 '+c.error+' · 已取消 '+c.cancelled));
  if(s.cancelling) batchStatus.appendChild(el('div','bs-cancel','正在取消：当前任务完成后停止'));
  if(s.error) batchStatus.appendChild(el('div','bs-err','队列错误：'+s.error));
  if(s.running){
    const runJob=jobs.find(j=>j&&j.state==='running');
    // `jobs` includes this account's history, so an index/length fraction would
    // count old tasks. Show the current task name; the original counts row has
    // the queued/running/done numbers.
    batchStatus.appendChild(el('div','bs-running',runJob
      ?('当前任务：'+String(runJob.name||'未命名任务'))
      :'队列运行中，正在准备下一个任务…'));
  }
  if(jobs.length){
    const list=el('div','bj-list');
    for(const j of jobs) if(j&&typeof j==='object') list.appendChild(batchJobRow(j));
    batchStatus.appendChild(list);
  }else if(!s.running){
    batchStatus.appendChild(el('div','bs-empty','暂无任务。添加待办后点「开始队列」。'));
  }
  if(s.output_dir) batchStatus.appendChild(el('div','bs-dir','结果目录：'+s.output_dir));
}
function applyBatchStatus(res){
  if(!res||typeof res!=='object') return;
  const s=batchState;
  s.loaded=true;
  s.running=!!res.running; s.cancelling=!!res.cancelling;
  if(Array.isArray(res.jobs)) s.jobs=res.jobs;
  if(res.counts&&typeof res.counts==='object') s.counts=res.counts;
  if(res.output_dir!=null) s.output_dir=String(res.output_dir||'');
  if(res.username!=null&&String(res.username)) s.username=String(res.username);
  s.error=res.error!=null?String(res.error||''):'';
  if(!batchOpen) return;
  const uname=String((acct.user||{}).username||s.username||'');
  batchTitle.textContent='批量任务'+(uname?' · '+uname:'');
  renderBatchStatus(false);
  updateBatchButtons();
}
function resetBatchLocal(clearPending){
  stopBatchPoll();
  batchState=freshBatchState(); batchSig=''; batchStatusError='';
  if(clearPending){ pendingTasks=[]; pasteSeq=0; batchPrompt.value=''; }
  refreshPending();
  if(batchOpen) renderBatchStatus(true);
}
function handleBatchRequiresAccount(error){
  const why=String(error||'').trim();
  wantBatchAfterLogin=true;
  batchState.running=false; batchState.cancelling=false;
  if(batchOpen) closeBatchModal(false);
  openAccountModal('login');
  showAcctNotice('批量任务队列需登录 GX 账号后解锁。'+(why?('（'+why+'）'):''),'warn','batch');
  toast('请先登录 GX 账号后再使用批量任务。','info');
}
function openBatchModal(){
  if(!acct.connected){
    if(!hasBridge('batch_status')){ const m=bridgeMissingMsg(); toast(m,'err'); openAccountModal('login'); return; }
    wantBatchAfterLogin=true;
    openAccountModal('login');
    showAcctNotice('批量任务队列需登录 GX 账号后解锁。','info','batch');
    toast('批量任务队列需登录 GX 账号后解锁。','info');
    return;
  }
  if(!hasBridge('batch_status')){ toast(bridgeMissingMsg(),'err'); return; }
  if(accountOpen) closeAccountModal(false);
  batchOpen=true;
  batchModal.classList.add('open');
  batchModal.setAttribute('aria-hidden','false');
  batchTitle.textContent='批量任务 · '+String((acct.user||{}).username||'');
  setBatchMsg(null);
  refreshPending();
  renderBatchStatus(true);
  scheduleBatchPoll(0);
  batchPrompt.focus();
}
function closeBatchModal(restoreFocus){
  if(!batchOpen) return;
  batchOpen=false;
  stopBatchPoll();
  batchModal.classList.remove('open');
  batchModal.setAttribute('aria-hidden','true');
  setBatchMsg(null);
  if(restoreFocus!==false&&!accountOpen) accountBtn.focus();
}
function batchEntry(){
  if(!hasBridge('batch_status')){ toast(bridgeMissingMsg(),'err'); openAccountModal('login'); return; }
  if(!acct.connected){
    wantBatchAfterLogin=true;
    openAccountModal('login');
    showAcctNotice('批量任务队列需登录 GX 账号后解锁。','info','batch');
    toast('批量任务队列需登录 GX 账号后解锁。','info');
    return;
  }
  openBatchModal();
}
async function pollBatchOnce(){
  if(!batchOpen||batchPollBusy) return;
  if(!hasBridge('batch_status')){ batchStatusError=bridgeMissingMsg(); renderBatchStatus(true); return; }
  batchPollBusy=true;
  let delay=3000;
  try{
    const res=await callBridge('batch_status');
    if(!batchOpen) return;
    if(res.requires_account){ handleBatchRequiresAccount(res.error); return; }
    if(res.ok===false){
      batchStatusError=String(res.error||'批量任务状态获取失败。');
      renderBatchStatus(true);
    }else{
      batchStatusError='';
      applyBatchStatus(res);
      delay=res.running?1000:3000;
    }
  }catch(err){
    batchStatusError=(err&&err.message)||String(err);
    renderBatchStatus(true);
  }finally{
    batchPollBusy=false;
    if(batchOpen) scheduleBatchPoll(delay);
  }
}
function addPastedTask(){
  const raw=batchPrompt.value;
  const text=raw.charCodeAt(0)===0xFEFF?raw.slice(1):raw;
  if(!text.trim()){ setBatchMsg('请先粘贴一条提示词。','err'); batchPrompt.focus(); return; }
  if(pendingTasks.length>=BATCH_MAX_ITEMS){ setBatchMsg('待办已达 20 个上限，请先开始队列或移除部分任务。','err'); return; }
  const n=[...text].length;
  if(n>BATCH_MAX_CHARS){ setBatchMsg('单条提示词不能超过 200,000 字符（当前 '+n+' 字符）。','err'); return; }
  pasteSeq++;
  pendingTasks.push({name:'粘贴-'+pasteSeq,prompt:text});
  batchPrompt.value='';
  setBatchMsg(null);
  refreshPending();
  batchPrompt.focus();
}
async function onBatchFiles(){
  const files=[...batchFiles.files||[]];
  batchFiles.value='';   // allow selecting the same file again later
  if(!files.length) return;
  const problems=[]; let added=0;
  for(const f of files){
    if(pendingTasks.length>=BATCH_MAX_ITEMS){ problems.push('待办已达 20 个上限，其余文件未加入'); break; }
    let text='';
    try{ text=await f.text(); }catch(err){ problems.push('读取《'+f.name+'》失败：'+((err&&err.message)||err)); continue; }
    if(text.charCodeAt(0)===0xFEFF) text=text.slice(1);
    if(!text.trim()){ problems.push('已跳过空文件《'+f.name+'》'); continue; }
    const n=[...text].length;
    if(n>BATCH_MAX_CHARS){ problems.push('《'+f.name+'》有 '+n+' 字符，超过 200,000 上限，已跳过'); continue; }
    pendingTasks.push({name:batchClipName(f.name),prompt:text});
    added++;
  }
  refreshPending();
  if(problems.length) setBatchMsg(problems.join('；')+(added?('。已加入 '+added+' 个文件任务。'):''),'err');
  else setBatchMsg(added?('已加入 '+added+' 个文件任务。'):null,'ok');
}
async function startBatch(){
  if(batchStarting) return;
  setBatchMsg(null);
  if(!acct.connected){ handleBatchRequiresAccount('请先登录 GX 账号'); return; }
  if(!hasBridge('batch_start')){ setBatchMsg(bridgeMissingMsg(),'err'); return; }
  if(!pendingTasks.length){ setBatchMsg('待办为空，请先添加至少一个任务。','err'); return; }
  if(pendingTasks.length>BATCH_MAX_ITEMS){ setBatchMsg('待办最多 20 个，请移除部分任务。','err'); return; }
  const effort=batchEffort.value;
  if(['off','low','high','xhigh'].indexOf(effort)<0){ setBatchMsg('思考档位无效。','err'); batchEffort.focus(); return; }
  const maxTokens=Number(batchMaxTokens.value.trim());
  if(!Number.isInteger(maxTokens)||maxTokens<1||maxTokens>8192){
    setBatchMsg('最大输出 tokens 需为 1–8192 的整数。','err'); batchMaxTokens.focus(); return; }
  const temperature=Number(batchTemp.value.trim());
  if(!Number.isFinite(temperature)||temperature<0||temperature>2){
    setBatchMsg('温度需为 0–2 之间的数字。','err'); batchTemp.focus(); return; }
  const port=parseInt(location.port||'8765',10);
  const items=pendingTasks.map(t=>({name:t.name,prompt:t.prompt}));
  batchStarting=true; updateBatchButtons(); setBatchMsg('正在启动队列…','info');
  try{
    const res=await callBridge('batch_start',{items:items,
      options:{effort:effort,max_tokens:maxTokens,temperature:temperature,repetition_penalty:1.05},
      port:Number.isFinite(port)?port:8765});
    if(res.requires_account){ batchStarting=false; handleBatchRequiresAccount(res.error); return; }
    if(res.ok===false){ setBatchMsg(String(res.error||'启动批量队列失败。'),'err'); return; }
    pendingTasks=[]; pasteSeq=0; batchPrompt.value='';
    batchStarting=false;
    refreshPending();
    setBatchMsg('队列已启动，待办已转入运行队列。','ok');
    applyBatchStatus(res);
    if(batchOpen) scheduleBatchPoll(res.running?1000:3000);
  }catch(err){
    setBatchMsg('启动批量队列失败：'+((err&&err.message)||String(err)),'err');
  }finally{
    batchStarting=false;
    updateBatchButtons();
    if(batchOpen&&!batchPollTimer&&!batchPollBusy) scheduleBatchPoll(1000);
  }
}
async function cancelBatch(){
  if(!hasBridge('batch_cancel')){ setBatchMsg(bridgeMissingMsg(),'err'); return; }
  if(batchState.cancelling) return;
  setBatchMsg(null);
  try{
    const res=await callBridge('batch_cancel');
    if(res.requires_account){ handleBatchRequiresAccount(res.error); return; }
    if(res.ok===false){ setBatchMsg(String(res.error||'取消队列失败。'),'err'); return; }
    applyBatchStatus(res);
    if(batchOpen) scheduleBatchPoll(res.cancelling?1000:3000);
    if(!res.cancelling&&!res.running) setBatchMsg('队列已停止。','info');
  }catch(err){
    setBatchMsg('取消队列失败：'+((err&&err.message)||String(err)),'err');
  }finally{
    updateBatchButtons();
  }
}
function refreshBatchNow(){
  if(batchPollBusy) return;
  stopBatchPoll();
  pollBatchOnce();
}
async function openBatchFolder(){
  if(!hasBridge('batch_open_folder')){ setBatchMsg(bridgeMissingMsg(),'err'); return; }
  setBatchMsg(null);
  try{
    const res=await callBridge('batch_open_folder');
    if(res.requires_account){ handleBatchRequiresAccount(res.error); return; }
    if(res.ok===false){ setBatchMsg(String(res.error||'打开结果文件夹失败。'),'err'); return; }
    setBatchMsg(res.path?('已打开结果文件夹：'+String(res.path)):'已打开结果文件夹。','ok');
  }catch(err){
    setBatchMsg('打开结果文件夹失败：'+((err&&err.message)||String(err)),'err');
  }
}
batchClose.addEventListener('click',()=>closeBatchModal());
batchClose2.addEventListener('click',()=>closeBatchModal());
batchModal.addEventListener('click',e=>{ if(e.target===batchModal) closeBatchModal(); });
batchAdd.addEventListener('click',addPastedTask);
batchPrompt.addEventListener('keydown',e=>{
  if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){ e.preventDefault(); addPastedTask(); }
});
batchFiles.addEventListener('change',onBatchFiles);
batchStart.addEventListener('click',startBatch);
batchCancel.addEventListener('click',cancelBatch);
batchRefresh.addEventListener('click',refreshBatchNow);
batchFolder.addEventListener('click',openBatchFolder);

/* ============================ modal keyboard ============================ */
function trapTab(e,root){
  const items=[...root.querySelectorAll('a[href],button:not([disabled]),input:not([disabled]):not([type="hidden"]),select:not([disabled]),textarea:not([disabled])')]
    .filter(n=>n.getClientRects().length>0);
  if(!items.length){ e.preventDefault(); return; }
  const first=items[0], last=items[items.length-1], active=document.activeElement;
  if(e.shiftKey){
    if(active===first||!root.contains(active)){ e.preventDefault(); last.focus(); }
  }else if(active===last||!root.contains(active)){ e.preventDefault(); first.focus(); }
}
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'){
    if(batchOpen){ e.preventDefault(); closeBatchModal(); return; }
    if(accountOpen){ e.preventDefault(); closeAccountModal(); return; }
  }
  if(e.key==='Tab'){
    if(batchOpen){ trapTab(e,batchModal); return; }
    if(accountOpen) trapTab(e,accountModal);
  }
});

/* ============================ init ============================ */
function initAccount(){
  if(hasBridge('account_status')) accountRefresh(true);
  let tries=0;
  const probe=setInterval(()=>{
    if(hasBridge('account_status')){ clearInterval(probe); if(!acct.loaded) accountRefresh(true); }
    else if(++tries>=8) clearInterval(probe);
  },1000);
}
refreshAccountUI();
refreshPending();
initAccount();
if(loadState()){ renderHistory(); } else { renderEmpty(); }
autoResize(); inp.focus();
</script>
</body>
</html>
"""
