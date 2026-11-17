/**
 * Interactive Client-Side AI Text Detector Heuristics
 * Real-time stylometric, burstiness, entropy, and synthetic probability calculations.
 */

(function () {
  "use strict";

  // Pre-configured sample texts for demonstration
  const SAMPLES = {
    ai: `Artificial intelligence has experienced significant advancements over the past decade, revolutionizing numerous fields including healthcare, finance, and education. Deep learning models, particularly transformer architectures, demonstrate an extraordinary capability to process natural language and generate remarkably fluent responses. Furthermore, machine learning systems continuously learn from extensive datasets to enhance their predictive precision and efficiency. As these computational technologies continue to evolve, they present profound implications for society, ethics, and the future of human labor. Consequently, understanding the mechanisms underpinning algorithmic decision-making remains an essential imperative for contemporary researchers.`,
    human: `I still remember the first time I tried coding in Python—nothing worked! I spent three whole hours staring at a syntax error, only to realize I forgot a colon at the end of an if-statement. Pretty humbling. Later that evening, my roommate showed me list comprehensions and my mind was completely blown. It felt like magic, honestly. Ever since, I've had a love-hate relationship with debugging late at night with cold tea on my desk.`
  };

  const DOM = {
    inputText: document.getElementById("input-text"),
    btnAnalyze: document.getElementById("btn-analyze"),
    btnSampleAi: document.getElementById("btn-sample-ai"),
    btnSampleHuman: document.getElementById("btn-sample-human"),
    charCounter: document.getElementById("char-counter"),
    verdictBanner: document.getElementById("verdict-banner"),
    verdictTitle: document.getElementById("verdict-title"),
    verdictDesc: document.getElementById("verdict-desc"),
    aiProbValue: document.getElementById("ai-prob-value"),
    humanProbValue: document.getElementById("human-prob-value"),
    burstinessValue: document.getElementById("burstiness-value"),
    ttrValue: document.getElementById("ttr-value"),
    entropyValue: document.getElementById("entropy-value"),
    statWords: document.getElementById("stat-words"),
    statSentences: document.getElementById("stat-sentences"),
    statAvgLen: document.getElementById("stat-avg-len"),
    statBigramRep: document.getElementById("stat-bigram-rep"),
    sentenceList: document.getElementById("sentence-list")
  };

  /**
   * Split string into individual sentences.
   */
  function splitSentences(text) {
    if (!text || !text.trim()) return [];
    const clean = text.trim();
    // Segment on standard sentence terminators followed by spaces
    const parts = clean.split(/(?<=[.?!])\s+/);
    return parts.filter(p => p.trim().length > 0);
  }

  /**
   * Split string into lowercase word tokens.
   */
  function tokenizeWords(text) {
    if (!text) return [];
    const matches = text.match(/\b[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?\b/g);
    return matches ? matches.map(m => m.toLowerCase()) : [];
  }

  /**
   * Compute Shannon entropy of tokens in bits.
   */
  function calculateEntropy(tokens) {
    if (!tokens || tokens.length === 0) return 0;
    const freq = {};
    for (const t of tokens) {
      freq[t] = (freq[t] || 0) + 1;
    }
    const total = tokens.length;
    let entropy = 0;
    for (const key in freq) {
      const p = freq[key] / total;
      if (p > 0) entropy -= p * Math.log2(p);
    }
    return entropy;
  }

  /**
   * Calculate full stylometric metrics.
   */
  function extractMetrics(text) {
    const clean = text.trim();
    const sentences = splitSentences(clean);
    const words = tokenizeWords(clean);

    if (words.length === 0) {
      return {
        wordCount: 0,
        sentenceCount: 0,
        avgSentenceLength: 0,
        sentenceStd: 0,
        burstiness: 0,
        ttr: 0,
        entropy: 0,
        bigramRep: 0,
        sentences: []
      };
    }

    const sentenceLengths = sentences.map(s => tokenizeWords(s).length).filter(l => l > 0);
    const avgLen = sentenceLengths.reduce((a, b) => a + b, 0) / (sentenceLengths.length || 1);

    let variance = 0;
    if (sentenceLengths.length > 1) {
      variance = sentenceLengths.reduce((acc, len) => acc + Math.pow(len - avgLen, 2), 0) / (sentenceLengths.length - 1);
    }
    const stdDev = Math.sqrt(variance);
    const burstiness = avgLen > 0 ? stdDev / avgLen : 0;

    // Type-Token Ratio
    const uniqueWords = new Set(words).size;
    const ttr = uniqueWords / words.length;

    // Shannon Entropy
    const entropy = calculateEntropy(words);

    // Bigram Repetition
    let bigramRep = 0;
    if (words.length >= 2) {
      const bigrams = [];
      for (let i = 0; i < words.length - 1; i++) {
        bigrams.push(`${words[i]} ${words[i + 1]}`);
      }
      const uniqueBigrams = new Set(bigrams).size;
      bigramRep = 1.0 - (uniqueBigrams / bigrams.length);
    }

    return {
      wordCount: words.length,
      sentenceCount: sentences.length,
      avgSentenceLength: avgLen,
      sentenceStd: stdDev,
      burstiness: burstiness,
      ttr: ttr,
      entropy: entropy,
      bigramRep: Math.max(0, bigramRep),
      sentences: sentences
    };
  }

  /**
   * Heuristic probability estimation based on stylometrics.
   */
  function estimateProbability(metrics) {
    if (metrics.wordCount < 6) {
      return 0.50;
    }

    const burstDelta = (0.45 - metrics.burstiness) * 3.8;
    const ttrDelta = (metrics.ttr - 0.65) * 2.2;
    const repScore = (metrics.bigramRep - 0.05) * 4.5;

    const logit = (0.45 * burstDelta) - (0.30 * ttrDelta) + (0.25 * repScore);
    const prob = 1.0 / (1.0 + Math.exp(-logit));
    return Math.min(0.98, Math.max(0.02, prob));
  }

  /**
   * Run evaluation and update interface.
   */
  function runAnalysis() {
    const text = DOM.inputText.value;
    const metrics = extractMetrics(text);
    const aiProb = estimateProbability(metrics);
    const humanProb = 1.0 - aiProb;

    // Update Banner
    DOM.verdictBanner.className = "verdict-banner";
    if (aiProb >= 0.70) {
      DOM.verdictBanner.classList.add("ai");
      DOM.verdictTitle.textContent = "Likely AI-Generated";
      DOM.verdictDesc.textContent = "High sentence uniformity, low burstiness, and regular syntactic distribution detected.";
    } else if (aiProb <= 0.35) {
      DOM.verdictBanner.classList.add("human");
      DOM.verdictTitle.textContent = "Likely Human-Written";
      DOM.verdictDesc.textContent = "Dynamic sentence variance, idiosyncratic cadence, and natural burstiness detected.";
    } else {
      DOM.verdictBanner.classList.add("mixed");
      DOM.verdictTitle.textContent = "Uncertain / Mixed Signals";
      DOM.verdictDesc.textContent = "Text demonstrates hybrid characteristics or is too concise for definitive attribution.";
    }

    // Update Numbers
    DOM.aiProbValue.textContent = `${(aiProb * 100).toFixed(1)}%`;
    DOM.humanProbValue.textContent = `${(humanProb * 100).toFixed(1)}%`;
    DOM.burstinessValue.textContent = metrics.burstiness.toFixed(3);
    DOM.ttrValue.textContent = metrics.ttr.toFixed(3);
    DOM.entropyValue.textContent = `${metrics.entropy.toFixed(2)} b`;

    DOM.statWords.textContent = metrics.wordCount;
    DOM.statSentences.textContent = metrics.sentenceCount;
    DOM.statAvgLen.textContent = `${metrics.avgSentenceLength.toFixed(1)} ± ${metrics.sentenceStd.toFixed(1)}`;
    DOM.statBigramRep.textContent = `${(metrics.bigramRep * 100).toFixed(1)}%`;

    // Render Sentences
    DOM.sentenceList.innerHTML = "";
    if (metrics.sentences.length === 0) {
      DOM.sentenceList.innerHTML = "<em>No text entered. Type or paste content above to evaluate.</em>";
    } else {
      metrics.sentences.forEach(sentence => {
        const sMetrics = extractMetrics(sentence);
        const sProb = estimateProbability(sMetrics);
        const span = document.createElement("span");
        span.className = "sentence-pill";
        if (sProb >= 0.65) span.classList.add("high-ai");
        else if (sProb <= 0.40) span.classList.add("low-ai");
        else span.classList.add("mid-ai");

        span.title = `AI Probability: ${(sProb * 100).toFixed(1)}%`;
        span.textContent = sentence + " ";
        DOM.sentenceList.appendChild(span);
      });
    }
  }

  // Event Listeners
  DOM.btnAnalyze.addEventListener("click", runAnalysis);

  DOM.inputText.addEventListener("input", function () {
    const chars = DOM.inputText.value.length;
    const words = tokenizeWords(DOM.inputText.value).length;
    DOM.charCounter.textContent = `${words} words · ${chars} chars`;
  });

  DOM.btnSampleAi.addEventListener("click", function () {
    DOM.inputText.value = SAMPLES.ai;
    DOM.inputText.dispatchEvent(new Event("input"));
    runAnalysis();
  });

  DOM.btnSampleHuman.addEventListener("click", function () {
    DOM.inputText.value = SAMPLES.human;
    DOM.inputText.dispatchEvent(new Event("input"));
    runAnalysis();
  });

  // Initial Run on Load
  DOM.btnSampleAi.click();
})();
