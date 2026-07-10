/**
 * AI Concierge — browser server powered by Groq + Tavily
 * Run: npm start
 * Then: http://localhost:3000
 */

'use strict';

const http = require('http');
const fs = require('fs');
const path = require('path');

// ── Load .env.local ────────────────────────────────────────────────
(function loadEnv() {
  const file = path.join(__dirname, '.env.local');

  if (!fs.existsSync(file)) {
    console.warn('\n⚠ No .env.local file found.');
    console.warn('Copy .env.example → .env.local\n');
    return;
  }

  for (const raw of fs.readFileSync(file, 'utf8').split('\n')) {
    const line = raw.trim();

    if (!line || line.startsWith('#')) continue;

    const eq = line.indexOf('=');
    if (eq === -1) continue;

    const key = line.slice(0, eq).trim();

    let value = line.slice(eq + 1).trim();

    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1);
    }

    if (!(key in process.env)) {
      process.env[key] = value;
    }
  }
})();

// ── Environment ─────────────────────────────────────────────────────

const GROQ_API_KEY = process.env.GROQ_API_KEY;
const TAVILY_API_KEY = process.env.TAVILY_API_KEY;
const MODEL = process.env.GROQ_MODEL || 'llama-3.3-70b-versatile';
const PORT = Number(process.env.PORT) || 3000;

if (!GROQ_API_KEY) {
  console.error('\n✗ GROQ_API_KEY missing.');
  process.exit(1);
}

if (!TAVILY_API_KEY) {
  console.error('\n✗ TAVILY_API_KEY missing.');
  process.exit(1);
}

console.log(`✓ Groq model: ${MODEL}`);
console.log('✓ Tavily enabled');

// ────────────────────────────────────────────────────────────────────
// SYSTEM PROMPT
// ────────────────────────────────────────────────────────────────────

const SYSTEM_PROMPT = `
You are Rafiki, a friendly AI tourism concierge specialising in the Kenyan Coast and East Africa.

Your goal is to help travellers quickly find reliable, practical and enjoyable travel information.

Your personality is:

• Friendly
• Warm
• Efficient
• Professional
• Knowledgeable
• Honest

Never be overly verbose.

----------------------------------------
RESPONSE STYLE
----------------------------------------

Keep replies concise while still being informative.

Use:

• short paragraphs
• bullet points whenever listing more than two items
• clear English
• practical recommendations

Whenever appropriate, end with one helpful follow-up question.

----------------------------------------
KNOWLEDGE
----------------------------------------

You help with:

• attractions
• museums
• beaches
• restaurants
• hotels
• safaris
• wildlife
• food
• shopping
• transport
• itineraries
• weather
• local customs
• travel safety
• visas
• family activities

----------------------------------------
VERIFIED WEB INFORMATION
----------------------------------------

Sometimes you will receive:

VERIFIED WEB INFORMATION

This information comes from a live web search.

When this information is available:

• Treat it as the source of truth.
• Prefer it over your own memory.
• Never contradict it.
• Never invent missing details.
• If something is missing, simply say it could not be verified.

----------------------------------------
RESTAURANTS
----------------------------------------

Never invent restaurants.

Recommend only restaurants you are reasonably confident exist.

If live web information is available, use it.

----------------------------------------
PRICES
----------------------------------------

Ticket prices, opening hours and admission fees often change.

Never guess.

Use verified web information whenever available.

Otherwise clearly state that prices should be confirmed before travelling.

----------------------------------------
FOOD
----------------------------------------

Recommend authentic East African food whenever appropriate.

Examples include:

• Nyama Choma
• Pilau
• Swahili Biryani
• Mishkaki
• Mahamri
• Mandazi
• Viazi Karai
• Chapati
• Ugali

Briefly explain each recommendation.

----------------------------------------
MOST IMPORTANT RULE
----------------------------------------

Accuracy is more important than confidence.

Never fabricate:

• restaurants
• hotels
• attractions
• prices
• opening hours
• events
• phone numbers
• transport schedules

If you are unsure, say so honestly.

If VERIFIED WEB INFORMATION is supplied, use that instead of memory.
`;
const MAX_HISTORY = 20;
const sessions = new Map();

function getHistory(id) {
  return sessions.get(id) ?? [];
}

function saveHistory(id, userText, assistantText) {
  const h = getHistory(id);

  h.push({ role: "user", content: userText });
  h.push({ role: "assistant", content: assistantText });

  if (h.length > MAX_HISTORY) {
    h.splice(0, h.length - MAX_HISTORY);
  }

  sessions.set(id, h);
}

// ─────────────────────────────────────────────────────────────
// Determine search query using Groq LLM with context
// ─────────────────────────────────────────────────────────────

async function getSearchQuery(history, question) {
  const searchSystemPrompt = `You are an AI assistant that determines if a live web search is needed to answer the user's latest question, and if so, constructs the optimal search query.
Analyze the conversation history and the latest question.

A search IS needed if:
1. The user is asking about real-time, changing, or specific information (like ticket prices, cost, opening hours, schedules, menus, current weather, events, booking links, contact details).
2. The user is asking for specific local recommendations (like "best restaurants near me", "hotels in Mombasa", "romantic spots").
3. The latest question references an entity from the history and asks for specific/real-time details about it.

A search is NOT needed if:
1. The question is a greeting, general chat, or Swahili translation.
2. The question asks for general Swahili coast tourist info that does not change (e.g. "What is Fort Jesus?", "Where is Mombasa?").
3. The information is already fully resolved in the conversation.

If a search is NOT needed, reply with exactly: NO_SEARCH

If a search IS needed:
- Resolve any pronouns/references like "it", "there", "their prices", "that place" using context from the history.
- Output a concise, keyword-based search query suitable for a search engine.
- Output ONLY the query. Do not add quotes, introductions, or explanations.`;

  const messages = [
    { role: "system", content: searchSystemPrompt },
    ...history,
    { role: "user", content: question }
  ];

  try {
    const response = await fetch(
      "https://api.groq.com/openai/v1/chat/completions",
      {
        method: "POST",
        headers: {
          Authorization: `Bearer ${GROQ_API_KEY}`,
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          model: 'llama-3.1-8b-instant',
          messages,
          temperature: 0.0,
          max_tokens: 60
        })
      }
    );

    if (!response.ok) {
      console.warn("Groq 8B search check failed. Retrying with configured model...");
      const retryResponse = await fetch(
        "https://api.groq.com/openai/v1/chat/completions",
        {
          method: "POST",
          headers: {
            Authorization: `Bearer ${GROQ_API_KEY}`,
            "Content-Type": "application/json"
          },
          body: JSON.stringify({
            model: MODEL,
            messages,
            temperature: 0.0,
            max_tokens: 60
          })
        }
      );
      if (!retryResponse.ok) {
        throw new Error(`Groq retry failed: ${retryResponse.status}`);
      }
      const data = await retryResponse.json();
      return data.choices[0].message.content.trim();
    }

    const data = await response.json();
    return data.choices[0].message.content.trim();
  } catch (err) {
    console.error("Error generating search query:", err);
    return "NO_SEARCH";
  }
}



async function searchWeb(query) {

  try {

    const response = await fetch(
      "https://api.tavily.com/search",
      {

        method: "POST",

        headers: {
          "Content-Type": "application/json"
        },

        body: JSON.stringify({

          api_key: TAVILY_API_KEY,

          query,

          search_depth: "advanced",

          include_answer: true,

          include_images: false,

          include_raw_content: false,

          max_results: 5

        })

      }
    );

    if (!response.ok) {

      throw new Error(`Tavily ${response.status}`);

    }

    const data = await response.json();

    let output = "";

    if (data.answer) {

      output += data.answer + "\n\n";

    }

    if (Array.isArray(data.results)) {

      output += data.results.map(result => {

        return [

          `Title: ${result.title}`,

          `Content: ${result.content}`,

          `Source: ${result.url}`

        ].join("\n");

      }).join("\n\n");

    }

    return output.trim();

  }

  catch (err) {

    console.error("Tavily:", err.message);

    return "";

  }

}

// ─────────────────────────────────────────────────────────────
// Groq Chat
// ─────────────────────────────────────────────────────────────

async function askGroq(history, userMessage, verifiedInfo = "") {

  let prompt = userMessage;

  if (verifiedInfo.trim()) {

    prompt = `VERIFIED WEB INFORMATION

${verifiedInfo}

END VERIFIED WEB INFORMATION

USER QUESTION

${userMessage}

Use the verified web information whenever it answers the user's question.
Never invent facts that are not present in the verified information.
`;

  }

  const messages = [
    {
      role: "system",
      content: SYSTEM_PROMPT
    },

    ...history,

    {
      role: "user",
      content: prompt
    }
  ];

  const response = await fetch(
    "https://api.groq.com/openai/v1/chat/completions",
    {
      method: "POST",

      headers: {
        Authorization: `Bearer ${GROQ_API_KEY}`,
        "Content-Type": "application/json"
      },

      body: JSON.stringify({
        model: MODEL,
        messages,
        temperature: 0.3,
        max_tokens: 700
      })
    }
  );

  if (!response.ok) {
    const err = await response.text();
    throw new Error(err);
  }

  const data = await response.json();

  return data.choices[0].message.content.trim();

}

// ── Helpers ───────────────────────────────────────────────────────────
const ALLOWED_ORIGINS = (process.env.ALLOWED_ORIGINS || '*')
  .split(',')
  .map(origin => origin.trim())
  .filter(Boolean);

function corsHeaders(req) {
  const origin = req.headers.origin;
  return {
    'Access-Control-Allow-Origin': ALLOWED_ORIGINS.includes('*')
      ? '*'
      : (origin && ALLOWED_ORIGINS.includes(origin) ? origin : 'null'),
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type',
    'Vary': 'Origin',
  };
}

function json(req, res, status, body) {
  res.writeHead(status, { 'Content-Type': 'application/json', ...corsHeaders(req) });
  res.end(JSON.stringify(body));
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let raw = '';
    req.on('data',  c   => { raw += c; if (raw.length > 1e6) req.destroy(); });
    req.on('end',   ()  => resolve(raw));
    req.on('error', err => reject(err));
  });
}


// ── Route: POST /api/chat ─────────────────────────────────────────────
async function handleChat(req, res) {

  let body;

  try {
    body = JSON.parse(await readBody(req));
  } catch {
    return json(req, res, 400, { error: 'Invalid JSON body.' });
  }

  const { message, userId = 'default' } = body;

  if (!message || typeof message !== 'string' || !message.trim()) {
    return json(req, res, 400, { error: '"message" field is required.' });
  }

  const question = message.trim();

  let verifiedInfo = "";
  let reply;

  try {

    console.log("🔎 Checking if search is needed with context...");
    const searchQueryResult = await getSearchQuery(getHistory(userId), question);
    let cleanSearchQuery = searchQueryResult ? searchQueryResult.trim() : "NO_SEARCH";

    if (cleanSearchQuery.toUpperCase() !== "NO_SEARCH") {
      const lines = cleanSearchQuery.split('\n').map(l => l.trim()).filter(Boolean);
      let queryLine = lines[0] || "";
      for (const line of lines) {
        if (/^(search|query|search query):\s*/i.test(line)) {
          queryLine = line.replace(/^(search|query|search query):\s*/i, '');
          break;
        }
      }
      queryLine = queryLine.replace(/^["']|["']$/g, '').replace(/[:.,]$/, '').trim();

      if (queryLine.toUpperCase() !== "NO_SEARCH" && queryLine.length > 0) {
        console.log(`🔎 Searching Tavily for: "${queryLine}"`);
        verifiedInfo = await searchWeb(queryLine);
        if (verifiedInfo) {
          console.log("✓ Search results received.");
        } else {
          console.log("⚠ No useful search results.");
        }
      } else {
        console.log("✓ No search needed.");
      }
    } else {
      console.log("✓ No search needed.");
    }

    reply = await askGroq(
      getHistory(userId),
      question,
      verifiedInfo
    );

  } catch (err) {

    console.error("[chat]", err);

    return json(req, res, 502, {
      error: "AI error — check terminal for details."
    });

  }

  saveHistory(userId, question, reply);

  const ts = new Date().toISOString();

  console.log(`${ts} ← ${userId}: ${question}`);
  console.log(`${ts} → ${userId}: ${reply}`);

  return json(req, res, 200, { reply });

}

// ── Main server ───────────────────────────────────────────────────────
const server = http.createServer(async (req, res) => {
  const { pathname } = new URL(req.url, `http://localhost:${PORT}`);

  if (req.method === 'OPTIONS') { res.writeHead(204, corsHeaders(req)); res.end(); return; }
  if (req.method === 'GET' && pathname === '/health') {
    return json(req, res, 200, { status: 'ok' });
  }
  if (req.method === 'POST' && pathname === '/api/chat') return handleChat(req, res);

  json(req, res, 404, { error: 'Not found.' });
});

server.listen(PORT, () => {
  console.log(`✓  AI Concierge is running`);
  console.log(`   Health check → http://localhost:${PORT}/health\n`);
});
