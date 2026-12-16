/* Pure vanilla JS runtime for IndicFin-Edge v2.2 (32.27 MB Selective-INT8 ONNX via onnxruntime-web).
 * Zero backend, zero PyTorch, zero build step. Matches Python src/bio_tagger.py & src/modeling_spec.py 1-to-1.
 */

(function (root) {
  "use strict";

  const HF_BASE_URL = "https://huggingface.co/anish595/indic-fin-edge-v2-onnx/resolve/main";
  const CACHE_NAME = "indic-fin-edge-v2-2-cache";
  const WASM_CDN_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  const MAX_LEN = 128;

  const DEFAULT_NOTIF_LABELS = ["EXPENSE", "INCOME", "BILL_OR_ORDER_ALERT", "SPAM_PROMO_OTP"];
  const DEFAULT_VOICE_LABELS = ["EXPENSE", "INCOME", "LENT", "BORROWED", "SPLIT_RETURN", "SAVINGS"];
  const DEFAULT_BIO_TAGS = ["O", "B-AMT", "I-AMT", "B-MERCH", "I-MERCH", "B-ACC", "I-ACC"];

  const PRESETS = [
    {
      mode: "notification",
      title: "SBI Currency-less Debit",
      text: "Dear UPI user A/C X3266 debited by 51.00 on date 14Dec26 trf to Pankaj Sehgal Refno 634812345678",
    },
    {
      mode: "notification",
      title: "Zepto Balance-First Trap",
      text: "Avl Bal Rs 14,520.00 after Rs 89.00 spent at Zepto Marketplace on Jupiter X3266",
    },
    {
      mode: "notification",
      title: "Myntra Promo Spam Trap",
      text: "Rs 500 credited to your Myntra promo wallet - shop before midnight",
    },
    {
      mode: "notification",
      title: "Dual-Head (Notification)",
      text: "Jio recharge 299 due tomorrow on XX4821",
    },
    {
      mode: "voice",
      title: "Dual-Head (Voice)",
      text: "Paid Rs 299 for Jio recharge",
    },
    {
      mode: "voice",
      title: "Hinglish Voice Expense",
      text: "kal raat coffee pe 180 uda diye",
    },
    {
      mode: "voice",
      title: "Hinglish Split Return",
      text: "nishtha ne 50 return kiye instamart ke",
    },
    {
      mode: "voice",
      title: "English Voice Lent",
      text: "spotted Rohan 500 until payday for cab",
    },
  ];

  // Matches Python src/bio_tagger.py _TOKEN_PATTERN
  const TOKEN_REGEX =
    /[A-Za-z0-9._-]+@[A-Za-z0-9.-]+|\d+(?:,\d+)*(?:\.\d+)?|[\u0900-\u0963\u0966-\u097F]+|[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*|\S/g;

  const AMOUNT_CLEAN_REGEX = /(?:rs\.?|inr|₹)?\s*(\d+(?:,\d+)*(?:\.\d+)?)/i;

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function tokenizeText(text) {
    if (!text || !String(text).trim()) {
      return [];
    }
    const matches = String(text).match(TOKEN_REGEX);
    return matches ? matches : [];
  }

  function parseIndianAmount(raw) {
    if (!raw || typeof raw !== "string") {
      return null;
    }
    const match = raw.trim().match(AMOUNT_CLEAN_REGEX);
    if (!match) {
      return null;
    }
    const numStr = match[1].replace(/,/g, "");
    const parsed = Number(numStr);
    return Number.isFinite(parsed) ? parsed : null;
  }

  function _isBertPunctuation(ch) {
    const code = ch.codePointAt(0);
    if (
      (code >= 33 && code <= 47) ||
      (code >= 58 && code <= 64) ||
      (code >= 91 && code <= 96) ||
      (code >= 123 && code <= 126)
    ) {
      return true;
    }
    return /[\p{P}\p{S}]/u.test(ch);
  }

  function _bertPreTokenizeWord(word) {
    // BertNormalizer (lowercase + NFD accent strip) + BertPreTokenizer punctuation split
    const normalized = String(word)
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .toLowerCase();

    const pieces = [];
    let current = "";
    for (const ch of normalized) {
      if (/\s/.test(ch)) {
        if (current) {
          pieces.push(current);
          current = "";
        }
      } else if (_isBertPunctuation(ch)) {
        if (current) {
          pieces.push(current);
          current = "";
        }
        pieces.push(ch);
      } else {
        current += ch;
      }
    }
    if (current) {
      pieces.push(current);
    }
    return pieces;
  }

  function _wordPieceTokenizePiece(piece, vocab, unkId) {
    if (!piece) {
      return [];
    }
    if (piece.length > 200) {
      return [unkId];
    }
    const subIds = [];
    let start = 0;
    let isBad = false;
    while (start < piece.length) {
      let end = piece.length;
      let curId = undefined;
      while (start < end) {
        const substr = (start > 0 ? "##" : "") + piece.slice(start, end);
        if (Object.prototype.hasOwnProperty.call(vocab, substr)) {
          curId = vocab[substr];
          break;
        }
        end -= 1;
      }
      if (curId === undefined) {
        isBad = true;
        break;
      }
      subIds.push(curId);
      start = end;
    }
    return isBad ? [unkId] : subIds;
  }

  function encodeWordPiece(words, vocab, maxLen = MAX_LEN) {
    const padId = vocab["[PAD]"] !== undefined ? vocab["[PAD]"] : 0;
    const unkId = vocab["[UNK]"] !== undefined ? vocab["[UNK]"] : 100;
    const clsId = vocab["[CLS]"] !== undefined ? vocab["[CLS]"] : 101;
    const sepId = vocab["[SEP]"] !== undefined ? vocab["[SEP]"] : 102;

    const inputIds = [clsId];
    const wordIds = [null];
    const safeWords = Array.isArray(words) ? words : [];

    for (let wIdx = 0; wIdx < safeWords.length; wIdx += 1) {
      if (inputIds.length >= maxLen - 1) {
        break;
      }
      const pieces = _bertPreTokenizeWord(safeWords[wIdx]);
      for (const piece of pieces) {
        const subIds = _wordPieceTokenizePiece(piece, vocab, unkId);
        for (const sid of subIds) {
          if (inputIds.length >= maxLen - 1) {
            break;
          }
          inputIds.push(sid);
          wordIds.push(wIdx);
        }
      }
    }

    inputIds.push(sepId);
    wordIds.push(null);

    const attentionMask = new Array(inputIds.length).fill(1);
    while (inputIds.length < maxLen) {
      inputIds.push(padId);
      attentionMask.push(0);
      wordIds.push(null);
    }

    return {
      inputIds: inputIds.slice(0, maxLen),
      attentionMask: attentionMask.slice(0, maxLen),
      wordIds: wordIds.slice(0, maxLen),
    };
  }

  function softmax(logits) {
    if (!logits || logits.length === 0) {
      return [];
    }
    const vals = Array.from(logits, Number);
    const maxVal = Math.max(...vals);
    const exps = vals.map((v) => Math.exp(v - maxVal));
    const total = exps.reduce((a, b) => a + b, 0);
    if (total <= 0) {
      return vals.map(() => 1.0 / vals.length);
    }
    return exps.map((e) => e / total);
  }

  function argmax(values) {
    let bestIdx = 0;
    let bestVal = Number(values[0]);
    for (let i = 1; i < values.length; i += 1) {
      const val = Number(values[i]);
      if (val > bestVal) {
        bestVal = val;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  function repairBioTags(bioTags, id2BioTag = DEFAULT_BIO_TAGS) {
    const allowed = new Set(id2BioTag);
    const repaired = [];
    let prevEntity = null;

    for (const tag of bioTags) {
      if (!allowed.has(tag) || tag === "O") {
        repaired.push("O");
        prevEntity = null;
        continue;
      }
      const dash = tag.indexOf("-");
      const prefix = tag.slice(0, dash);
      const entity = tag.slice(dash + 1);
      if (prefix === "B") {
        repaired.push(tag);
        prevEntity = entity;
      } else {
        repaired.push(prevEntity === entity ? tag : `B-${entity}`);
        prevEntity = entity;
      }
    }
    return repaired;
  }

  function decodeSubwordBioToWordTags(wordIds, bioPredIds, numWords, id2BioTag = DEFAULT_BIO_TAGS) {
    if (wordIds.length !== bioPredIds.length) {
      throw new Error(`Length mismatch: ${wordIds.length} != ${bioPredIds.length}`);
    }
    const wordTags = new Array(numWords).fill("O");
    const seen = new Set();

    for (let i = 0; i < wordIds.length; i += 1) {
      const wid = wordIds[i];
      if (wid === null || wid === undefined || seen.has(wid)) {
        continue;
      }
      if (wid >= 0 && wid < numWords) {
        const pid = Number(bioPredIds[i]);
        wordTags[wid] = id2BioTag[pid] || "O";
        seen.add(wid);
      }
    }
    return repairBioTags(wordTags, id2BioTag);
  }

  function bioToEntities(tokens, bioTags) {
    if (tokens.length !== bioTags.length) {
      throw new Error(`tokens (${tokens.length}) and bioTags (${bioTags.length}) length mismatch`);
    }
    const spans = { AMT: [], MERCH: [], ACC: [] };
    let currentType = null;
    let currentTokens = [];

    function flush() {
      if (currentType && currentTokens.length > 0 && spans[currentType].length === 0) {
        spans[currentType] = currentTokens.slice();
      }
      currentType = null;
      currentTokens = [];
    }

    for (let i = 0; i < tokens.length; i += 1) {
      const tok = tokens[i];
      const tag = bioTags[i];
      if (tag === "O") {
        flush();
        continue;
      }
      const dash = tag.indexOf("-");
      const prefix = tag.slice(0, dash);
      const ent = tag.slice(dash + 1);
      if (prefix === "B") {
        flush();
        currentType = ent;
        currentTokens = [tok];
      } else if (prefix === "I" && currentType === ent) {
        currentTokens.push(tok);
      } else {
        flush();
        currentType = ent;
        currentTokens = [tok];
      }
    }
    flush();

    const amountText = spans.AMT.length > 0 ? spans.AMT.join(" ") : null;
    const amount = amountText ? parseIndianAmount(amountText) : null;
    const merchant = spans.MERCH.length > 0 ? spans.MERCH.join(" ") : null;
    const account = spans.ACC.length > 0 ? spans.ACC.join(" ") : null;

    return { amount, amountText, merchant, account };
  }

  function getConfidenceTier(confidence) {
    const score = Number(confidence);
    if (!Number.isFinite(score) || score < 0.45) {
      return {
        tier: "low",
        label: "Low Confidence",
        className: "conf-badge low badge-low",
        needsConfirmation: true,
      };
    }
    if (score < 0.80) {
      return {
        tier: "confirm",
        label: "Needs Confirmation",
        className: "conf-badge confirm",
        needsConfirmation: true,
      };
    }
    return {
      tier: "high",
      label: "High Confidence",
      className: "conf-badge high",
      needsConfirmation: false,
    };
  }

  function postprocessOutputs({
    tokens,
    wordIds,
    taskType,
    notifLogits,
    voiceLogits,
    bioLogits,
    notifLabels = DEFAULT_NOTIF_LABELS,
    voiceLabels = DEFAULT_VOICE_LABELS,
    bioTagsVocab = DEFAULT_BIO_TAGS,
  }) {
    const isNotif = taskType === "notification";
    const labels = isNotif ? notifLabels : voiceLabels;
    const probs = softmax(isNotif ? notifLogits : voiceLogits);
    const predIdx = argmax(probs);
    const label = labels[predIdx];
    const confidence = Number(probs[predIdx].toFixed(4));
    const tierInfo = getConfidenceTier(confidence);
    const needsConfirmation = tierInfo.needsConfirmation;

    const probMap = {};
    for (let i = 0; i < labels.length; i += 1) {
      probMap[labels[i]] = Number(probs[i].toFixed(4));
    }

    if (!tokens || tokens.length === 0) {
      return {
        label,
        confidence,
        confidenceTier: tierInfo.tier,
        confidenceLabel: tierInfo.label,
        needsConfirmation,
        probabilities: probMap,
        amount: null,
        amountText: null,
        merchant: null,
        account: null,
        bioTags: [],
        tokens: [],
      };
    }

    const bioPredIds = bioLogits.map((step) => argmax(step));
    let bioTags = decodeSubwordBioToWordTags(wordIds, bioPredIds, tokens.length, bioTagsVocab);

    // Zero-Leakage Spam Invariant: SPAM_PROMO_OTP never emits entities
    if (isNotif && label === "SPAM_PROMO_OTP") {
      bioTags = new Array(tokens.length).fill("O");
      return {
        label,
        confidence,
        confidenceTier: tierInfo.tier,
        confidenceLabel: tierInfo.label,
        needsConfirmation,
        probabilities: probMap,
        amount: null,
        amountText: null,
        merchant: null,
        account: null,
        bioTags,
        tokens,
      };
    }

    const entities = bioToEntities(tokens, bioTags);
    return {
      label,
      confidence,
      confidenceTier: tierInfo.tier,
      confidenceLabel: tierInfo.label,
      needsConfirmation,
      probabilities: probMap,
      amount: entities.amount,
      amountText: entities.amountText,
      merchant: entities.merchant,
      account: entities.account,
      bioTags,
      tokens,
    };
  }

  // Browser Cache API + streaming progress loader
  async function fetchWithCache(url, onProgress) {
    let cache = null;
    if (typeof caches !== "undefined") {
      cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        return { buffer: await cached.arrayBuffer(), fromCache: true };
      }
    }

    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status} fetching ${url}`);
    }

    const contentLength = Number(response.headers.get("Content-Length") || 0);
    if (!response.body || typeof response.body.getReader !== "function") {
      const buf = await response.arrayBuffer();
      if (cache) {
        await cache.put(url, new Response(buf, { headers: { "Content-Type": "application/octet-stream" } }));
      }
      return { buffer: buf, fromCache: false };
    }

    const reader = response.body.getReader();
    const chunks = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      chunks.push(value);
      received += value.byteLength;
      if (onProgress) {
        onProgress(received, contentLength);
      }
    }

    const merged = new Uint8Array(received);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.byteLength;
    }

    if (cache) {
      await cache.put(
        url,
        new Response(merged.buffer, {
          headers: { "Content-Type": response.headers.get("Content-Type") || "application/octet-stream" },
        })
      );
    }
    return { buffer: merged.buffer, fromCache: false };
  }

  const state = {
    mode: "notification",
    session: null,
    vocab: null,
    notifLabels: DEFAULT_NOTIF_LABELS,
    voiceLabels: DEFAULT_VOICE_LABELS,
    bioTagsVocab: DEFAULT_BIO_TAGS,
  };

  async function initBrowserApp() {
    if (typeof document === "undefined" || typeof ort === "undefined") {
      return;
    }

    const offlineBadge = document.getElementById("offline-badge");
    const progressLabel = document.getElementById("progress-label");
    const progressMb = document.getElementById("progress-mb");
    const progressBar = document.getElementById("progress-bar");
    const runBtn = document.getElementById("run-btn");
    const inputText = document.getElementById("input-text");
    const presetsGrid = document.getElementById("presets-grid");
    const btnNotif = document.getElementById("btn-mode-notif");
    const btnVoice = document.getElementById("btn-mode-voice");

    function setMode(mode) {
      state.mode = mode;
      btnNotif.classList.toggle("active", mode === "notification");
      btnVoice.classList.toggle("active", mode === "voice");
    }

    btnNotif.addEventListener("click", () => setMode("notification"));
    btnVoice.addEventListener("click", () => setMode("voice"));

    PRESETS.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn";
      const tagClass = p.mode === "voice" ? "preset-tag voice" : "preset-tag";
      btn.innerHTML = `<span class="${tagClass}">${escapeHtml(p.mode)}</span><br/>${escapeHtml(p.title)}`;
      btn.addEventListener("click", () => {
        setMode(p.mode);
        inputText.value = p.text;
        if (state.session) {
          runInference();
        }
      });
      presetsGrid.appendChild(btn);
    });

    inputText.value = PRESETS[0].text;
    runBtn.addEventListener("click", runInference);

    try {
      // Safe single-threaded WASM setup (works without COOP/COEP SharedArrayBuffer headers)
      ort.env.wasm.wasmPaths = WASM_CDN_BASE;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;

      progressLabel.textContent = "Loading tokenizer.json & label_map.json...";
      const [tokRes, lblRes] = await Promise.all([
        fetchWithCache(`${HF_BASE_URL}/tokenizer.json`),
        fetchWithCache(`${HF_BASE_URL}/label_map.json`).catch(() => null),
      ]);

      const tokJson = JSON.parse(new TextDecoder("utf-8").decode(tokRes.buffer));
      const vocab = Object.assign({}, tokJson.model && tokJson.model.vocab ? tokJson.model.vocab : {});
      if (Array.isArray(tokJson.added_tokens)) {
        for (const t of tokJson.added_tokens) {
          vocab[t.content] = t.id;
        }
      }
      state.vocab = vocab;

      if (lblRes) {
        const lm = JSON.parse(new TextDecoder("utf-8").decode(lblRes.buffer));
        if (lm.id2notif_label) {
          state.notifLabels = Object.keys(lm.id2notif_label)
            .sort((a, b) => Number(a) - Number(b))
            .map((k) => lm.id2notif_label[k]);
        }
        if (lm.id2voice_label) {
          state.voiceLabels = Object.keys(lm.id2voice_label)
            .sort((a, b) => Number(a) - Number(b))
            .map((k) => lm.id2voice_label[k]);
        }
        if (lm.id2bio_tag) {
          state.bioTagsVocab = Object.keys(lm.id2bio_tag)
            .sort((a, b) => Number(a) - Number(b))
            .map((k) => lm.id2bio_tag[k]);
        }
      }

      progressLabel.textContent = "Downloading model_int8.onnx (32.27 MB)...";
      const modelRes = await fetchWithCache(`${HF_BASE_URL}/model_int8.onnx`, (received, total) => {
        const mb = (received / (1024 * 1024)).toFixed(1);
        const totMb = total > 0 ? (total / (1024 * 1024)).toFixed(1) : "32.3";
        const pct = total > 0 ? Math.min(100, Math.round((received / total) * 100)) : 50;
        progressMb.textContent = `${mb} / ${totMb} MB`;
        progressBar.style.width = `${pct}%`;
      });

      progressBar.style.width = "100%";
      progressMb.textContent = "32.3 / 32.3 MB";
      progressLabel.textContent = "Initializing ONNX Runtime WebAssembly session...";

      state.session = await ort.InferenceSession.create(modelRes.buffer, {
        executionProviders: ["wasm"],
      });

      offlineBadge.textContent = "100% Offline Ready — Turn off Wi-Fi & test";
      offlineBadge.className = "badge badge-ready";
      progressLabel.textContent = modelRes.fromCache
        ? "Loaded from Browser Cache API (0 network bytes)."
        : "Model cached in Browser Cache API for offline use.";
      runBtn.disabled = false;
      runBtn.textContent = "Parse Locally (WASM)";
      runInference();
    } catch (err) {
      offlineBadge.textContent = "Model Load Error";
      offlineBadge.className = "badge badge-error";
      progressLabel.textContent = `Error: ${err && err.message ? err.message : String(err)}`;
    }
  }

  async function runInference() {
    if (!state.session || !state.vocab) {
      return;
    }
    const text = document.getElementById("input-text").value;
    const tokens = tokenizeText(text);
    const safeTokens = tokens.length > 0 ? tokens : ["[PAD]"];
    const enc = encodeWordPiece(safeTokens, state.vocab, MAX_LEN);

    const feeds = {};
    const inputNames = state.session.inputNames || ["input_ids", "attention_mask"];
    if (inputNames.includes("input_ids")) {
      feeds.input_ids = new ort.Tensor("int64", BigInt64Array.from(enc.inputIds, (v) => BigInt(v)), [1, MAX_LEN]);
    }
    if (inputNames.includes("attention_mask")) {
      feeds.attention_mask = new ort.Tensor(
        "int64",
        BigInt64Array.from(enc.attentionMask, (v) => BigInt(v)),
        [1, MAX_LEN]
      );
    }
    if (inputNames.includes("token_type_ids")) {
      feeds.token_type_ids = new ort.Tensor("int64", new BigInt64Array(MAX_LEN), [1, MAX_LEN]);
    }

    const t0 = performance.now();
    const outputs = await state.session.run(feeds);
    const latencyMs = performance.now() - t0;

    const outNames = state.session.outputNames || Object.keys(outputs);
    const notifTensor = outputs.notif_logits || outputs[outNames[0]];
    const voiceTensor = outputs.voice_logits || outputs[outNames[1]];
    const bioTensor = outputs.bio_logits || outputs[outNames[2]];

    const seqLen = MAX_LEN;
    const numBioTags = state.bioTagsVocab.length;
    const bioFlat = bioTensor.data;
    const bioLogits = [];
    for (let t = 0; t < seqLen; t += 1) {
      const start = t * numBioTags;
      bioLogits.push(Array.from(bioFlat.slice(start, start + numBioTags)));
    }

    const pred = postprocessOutputs({
      tokens,
      wordIds: enc.wordIds,
      taskType: state.mode,
      notifLogits: Array.from(notifTensor.data),
      voiceLogits: Array.from(voiceTensor.data),
      bioLogits,
      notifLabels: state.notifLabels,
      voiceLabels: state.voiceLabels,
      bioTagsVocab: state.bioTagsVocab,
    });

    renderResult(pred, latencyMs);
  }

  function renderResult(pred, latencyMs) {
    document.getElementById("latency-pill").textContent = `${latencyMs.toFixed(1)} ms (WASM)`;
    document.getElementById("intent-pill").textContent = pred.label;
    document.getElementById("conf-value").textContent = `${(pred.confidence * 100).toFixed(1)}%`;

    const confBadge = document.getElementById("conf-badge");
    const tierInfo = getConfidenceTier(pred.confidence);
    confBadge.textContent = tierInfo.label;
    confBadge.className = tierInfo.className;

    document.getElementById("ent-amount").textContent =
      pred.amount !== null && pred.amount !== undefined ? `₹${pred.amount.toLocaleString("en-IN", { maximumFractionDigits: 2 })}` : "—";
    document.getElementById("ent-merchant").textContent = pred.merchant ? pred.merchant : "—";
    document.getElementById("ent-account").textContent = pred.account ? pred.account : "—";

    const bioStrip = document.getElementById("bio-strip");
    if (pred.tokens.length === 0) {
      bioStrip.innerHTML = '<span class="muted">No tokens.</span>';
    } else {
      bioStrip.innerHTML = pred.tokens
        .map((tok, i) => {
          const tag = pred.bioTags[i] || "O";
          const entCls = tag === "O" ? "" : ` tag-${tag.split("-")[1]}`;
          return `<span class="bio-chip${entCls}"><span>${escapeHtml(tok)}</span><span class="bio-tag-lbl">${escapeHtml(tag)}</span></span>`;
        })
        .join("");
    }

    const probBars = document.getElementById("prob-bars");
    probBars.innerHTML = Object.entries(pred.probabilities)
      .sort((a, b) => b[1] - a[1])
      .map(([lbl, p]) => {
        const pct = Math.max(0, Math.min(100, p * 100)).toFixed(1);
        return `<div class="prob-row"><span class="mono">${escapeHtml(lbl)}</span><div class="prob-track"><div class="prob-fill" style="width:${pct}%"></div></div><span class="mono">${pct}%</span></div>`;
      })
      .join("");
  }

  const exportedApi = {
    HF_BASE_URL,
    CACHE_NAME,
    WASM_CDN_BASE,
    MAX_LEN,
    PRESETS,
    DEFAULT_NOTIF_LABELS,
    DEFAULT_VOICE_LABELS,
    DEFAULT_BIO_TAGS,
    escapeHtml,
    tokenizeText,
    parseIndianAmount,
    encodeWordPiece,
    softmax,
    argmax,
    repairBioTags,
    decodeSubwordBioToWordTags,
    bioToEntities,
    getConfidenceTier,
    postprocessOutputs,
  };

  root.__IndicFinEdge = exportedApi;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = exportedApi;
  }

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", initBrowserApp);
    } else {
      initBrowserApp();
    }
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
