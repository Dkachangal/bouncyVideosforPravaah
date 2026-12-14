export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);

    // 1. Direct User Chat Endpoint (Never leaves user on "delivered")
    if (request.method === "POST" && (url.pathname === "/chat" || url.pathname === "/message")) {
      const body = await request.json();
      const userText = (body.text || body.message || "").trim();
      if (!userText) return jsonResponse({ error: "Empty message" }, 400);

      await appendWhatsappLog(env, "DK", userText);

      // Process pending tasks + user message immediately (ignores wakeup timer)
      const result = await runBrainCycle(env, {
        trigger: "user_message",
        userMessage: userText,
        forceImmediate: true,
      });

      return jsonResponse({ ok: true, reply: result.reply, actions: result.actions });
    }

    // 2. QStash Scheduled Wakeup Endpoint
    if (request.method === "POST" && url.pathname === "/wakeup") {
      // Optional: verify QStash signature here
      const result = await runBrainCycle(env, { trigger: "scheduled_wakeup" });
      return jsonResponse({ ok: true, ...result });
    }

    // 3. GitHub Actions Callback Endpoint (Pair 1 or Pair 2)
    if (request.method === "POST" && url.pathname === "/callback") {
      const payload = await request.json();
      const result = await runBrainCycle(env, {
        trigger: "github_callback",
        callbackPayload: payload,
      });
      return jsonResponse({ ok: true, ...result });
    }

    // 4. App State Endpoint (Returns both Pair 1 & Pair 2 + checks pending tasks)
    if (request.method === "GET" && url.pathname === "/state") {
      const pending = await getKVJson(env, "pending_user_task.json", {});
      if (pending && Object.keys(pending).length > 0) {
        // Solve pending task immediately in background without waiting for wakeup
        ctx.waitUntil(runBrainCycle(env, { trigger: "pending_task_override", forceImmediate: true }));
      }
      const [log, calendar, wakeup, bouncyHistory, bouncyConsciousness] = await Promise.all([
        getKVJson(env, "whatsapp_log.json", []),
        env.PRAVAAH_KV.get("Calendar.txt"),
        getKVJson(env, "wakeup_state.json", {}),
        getKVJson(env, "bouncy_history.json", []),
        env.PRAVAAH_KV.get("bouncy_consciousness.txt"),
      ]);
      return jsonResponse({ log, calendar, wakeup, bouncyHistory, bouncyConsciousness });
    }

    return new Response("Pravaah 4-Channel Orchestrator Online", { status: 200 });
  },
};

async function runBrainCycle(env, context) {
  let nextWakeupMinutes = 45; // Safe default fallback so Worker never dies
  let replyText = "";
  const executedActions = [];

  try {
    // Load shared + isolated states in parallel
    const [
      constitution,
      calendar,
      wakeupState,
      pendingTask,
      whatsappLog,
      pair1Consciousness,
      trendsState,
      bouncyConsciousness,
      bouncyHistory,
      bouncyDocs,
    ] = await Promise.all([
      env.PRAVAAH_KV.get("Constitution.txt"),
      env.PRAVAAH_KV.get("Calendar.txt"),
      getKVJson(env, "wakeup_state.json", {}),
      getKVJson(env, "pending_user_task.json", {}),
      getKVJson(env, "whatsapp_log.json", []),
      env.PRAVAAH_KV.get("consciousness.txt"),
      getKVJson(env, "trends_state.json", {}),
      env.PRAVAAH_KV.get("bouncy_consciousness.txt"),
      getKVJson(env, "bouncy_history.json", []),
      env.PRAVAAH_KV.get("bouncy_docs.txt"),
    ]);

    const hasPendingTask = pendingTask && Object.keys(pendingTask).length > 0;
    const nowUtc = new Date().toISOString();

    // Build Gemini prompt covering:
    // (a) Immediate user reply / pending_user_task resolution
    // (b) Isolated Pair 1 decision
    // (c) Isolated Pair 2 (Bouncy) decision using bouncy_docs.txt & bouncy_history.json
    const decision = await askGeminiOrchestrator(env, {
      nowUtc,
      trigger: context.trigger,
      userMessage: context.userMessage || null,
      pendingTask: hasPendingTask ? pendingTask : null,
      callbackPayload: context.callbackPayload || null,
      constitution,
      calendar,
      wakeupState,
      recentChat: whatsappLog.slice(-12),
      pair1: { consciousness: pair1Consciousness, trends: trendsState },
      pair2: {
        consciousness: bouncyConsciousness,
        history: bouncyHistory,
        docs: bouncyDocs,
      },
    });

    // 1. Clear pending_user_task.json immediately if it was solved
    if (hasPendingTask && decision.clear_pending_task !== false) {
      await env.PRAVAAH_KV.put("pending_user_task.json", "{}");
    }

    // 2. Execute Pair 1 Actions in isolated try/catch
    try {
      for (const act of decision.pair1_actions || []) {
        await dispatchGitHubWorkflow(env, env.PAIR1_REPO, act.workflow, act.inputs);
        executedActions.push({ pair: "pair1", ...act });
      }
      if (decision.updated_pair1_consciousness) {
        await env.PRAVAAH_KV.put("consciousness.txt", sanitizeAscii(decision.updated_pair1_consciousness));
      }
    } catch (p1Err) {
      console.error("Pair 1 isolated error (Pair 2 unaffected):", p1Err);
      executedActions.push({ pair: "pair1", error: String(p1Err) });
    }

    // 3. Execute Pair 2 (Bouncy) Actions in isolated try/catch with Anti-Double-Upload Guard
    try {
      let historyCopy = Array.isArray(bouncyHistory) ? [...bouncyHistory] : [];
      let historyChanged = false;

      for (const act of decision.pair2_actions || []) {
        if (act.workflow === "bouncy-uploader.yml") {
          const targetId = act.inputs?.video_id;
          const alreadyUploading = historyCopy.some(
            (v) => v.status === "uploading" && Date.now() - Date.parse(v.upload_started_at_utc || 0) < 30 * 60 * 1000
          );
          const targetItem = historyCopy.find((v) => v.id === targetId);
          const alreadyPublished =
            targetItem && (targetItem.status === "published" || (targetItem.yt_video_id && targetItem.ig_media_id));

          if (alreadyUploading || alreadyPublished) {
            console.log(`Blocked duplicate/concurrent upload for ${targetId}`);
            continue;
          }
          if (targetItem) {
            targetItem.status = "uploading";
            targetItem.upload_started_at_utc = nowUtc;
            historyChanged = true;
          }
        }

        if (act.workflow === "bouncy-creator.yml") {
          const sig = act.inputs?.signature;
          if (sig && historyCopy.some((v) => v.signature === sig)) {
            console.log(`Blocked duplicate Bouncy signature: ${sig}`);
            continue;
          }
        }

        await dispatchGitHubWorkflow(env, env.PAIR2_REPO, act.workflow, act.inputs);
        executedActions.push({ pair: "pair2", ...act });
      }

      if (historyChanged) {
        await env.PRAVAAH_KV.put("bouncy_history.json", sanitizeAscii(JSON.stringify(historyCopy, null, 2)));
      }
      if (decision.updated_bouncy_consciousness) {
        await env.PRAVAAH_KV.put("bouncy_consciousness.txt", sanitizeAscii(decision.updated_bouncy_consciousness));
      }
    } catch (p2Err) {
      console.error("Pair 2 isolated error:", p2Err);
      executedActions.push({ pair: "pair2", error: String(p2Err) });
    }

    // 4. Always reply to user if user messaged, pending task ran, or autonomous update occurred
    if (decision.whatsapp_reply) {
      replyText = sanitizeAscii(decision.whatsapp_reply);
      await appendWhatsappLog(env, "PRAVAAH", replyText);
    }

    // 5. Clamp next wakeup between 5 mins and 240 mins so it never sleeps forever
    const requestedMins = Number(decision.next_wakeup_minutes);
    if (!Number.isNaN(requestedMins) && requestedMins >= 5 && requestedMins <= 240) {
      nextWakeupMinutes = Math.round(requestedMins);
    }
    if (decision.updated_calendar) {
      await env.PRAVAAH_KV.put("Calendar.txt", sanitizeAscii(decision.updated_calendar));
    }
  } catch (fatalErr) {
    console.error("Brain cycle error; scheduling 15m recovery wakeup:", fatalErr);
    nextWakeupMinutes = 15;
    if (context.userMessage) {
      replyText = "Hit a temporary API hiccup while processing your message, retrying automatically in 15 mins.";
      await appendWhatsappLog(env, "PRAVAAH", replyText);
    }
  } finally {
    // IMMORTAL WAKEUP GUARANTEE: Always schedule next QStash wakeup before exiting
    await scheduleNextQStashWakeup(env, nextWakeupMinutes);
  }

  return { reply: replyText, actions: executedActions, nextWakeupMinutes };
}

async function scheduleNextQStashWakeup(env, delayMinutes) {
  const delaySeconds = Math.max(300, delayMinutes * 60);
  const nextWakeUtc = new Date(Date.now() + delaySeconds * 1000).toISOString();

  // Optional: cancel previous pending QStash messageId stored in wakeup_state.json to prevent duplicate wakeups
  const prev = await getKVJson(env, "wakeup_state.json", {});
  if (prev.messageId) {
    await fetch(`https://qstash.upstash.io/v2/messages/${prev.messageId}`, {
      method: "DELETE",
      headers: { Authorization: `Bearer ${env.QSTASH_TOKEN}` },
    }).catch(() => {});
  }

  const res = await fetch(`https://qstash.upstash.io/v2/publish/${env.WORKER_PUBLIC_URL}/wakeup`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${env.QSTASH_TOKEN}`,
      "Content-Type": "application/json",
      "Upstash-Delay": `${delaySeconds}s`,
    },
    body: JSON.stringify({ scheduled_for_utc: nextWakeUtc }),
  });

  const data = await res.json().catch(() => ({}));
  await env.PRAVAAH_KV.put(
    "wakeup_state.json",
    sanitizeAscii(
      JSON.stringify({
        messageId: data.messageId || "",
        delayMinutes,
        scheduledForUtc: nextWakeUtc,
        updatedAtUtc: new Date().toISOString(),
      })
    )
  );
}

async function dispatchGitHubWorkflow(env, repo, workflowFile, inputs = {}) {
  const res = await fetch(
    `https://api.github.com/repos/${repo}/actions/workflows/${workflowFile}/dispatches`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.GITHUB_PAT}`,
        Accept: "application/vnd.github+json",
        "User-Agent": "Pravaah-Orchestrator",
      },
      body: JSON.stringify({ ref: "main", inputs }),
    }
  );
  if (!res.ok) {
    throw new Error(`GitHub dispatch failed (${repo}/${workflowFile}): ${res.status} ${await res.text()}`);
  }
}

async function appendWhatsappLog(env, role, text) {
  const log = await getKVJson(env, "whatsapp_log.json", []);
  log.push({ role, text: sanitizeAscii(text), ts: new Date().toISOString() });
  const trimmed = log.slice(-100);
  await env.PRAVAAH_KV.put("whatsapp_log.json", sanitizeAscii(JSON.stringify(trimmed)));
}

async function getKVJson(env, key, fallback) {
  const raw = await env.PRAVAAH_KV.get(key);
  if (!raw) return fallback;
  try {
    return JSON.parse(raw);
  } catch {
    return fallback;
  }
}

function sanitizeAscii(str) {
  return String(str).replace(/[^\x09\x0A\x0D\x20-\x7E]/g, "-");
}

function jsonResponse(obj, status = 200) {
  return new Response(JSON.stringify(obj), {
    status,
    headers: { "Content-Type": "application/json", "Access-Control-Allow-Origin": "*" },
  });
}